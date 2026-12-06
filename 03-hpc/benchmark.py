"""Benchmark reproduzível para comparar inferência escalar, vetorizada e paralela."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import platform
import statistics
import time

# Configurar limites de threads BLAS antes de importar NumPy e criar processos spawn.
VARS_THREADS_BLAS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _var in VARS_THREADS_BLAS:
    os.environ.setdefault(_var, "1")

import numpy as np

from inferencia import (
    _inicializar_worker,
    _tarefa_vazia,
    contar_tarefas,
    observar_threads_workers,
    prever_paralelo,
    prever_vetorizado,
)
from mlp import ATOL, BASE, RTOL, carregar_modelo, prever_referencia


CONJUNTOS_PADRAO = ("pequeno", "medio", "grande")
RESULTADOS_PADRAO = BASE / "resultados"


def obter_modelo_cpu() -> str:
    """Retorna descrição da CPU quando disponível no sistema."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for linha in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if linha.lower().startswith("model name"):
                _, _, valor = linha.partition(":")
                if valor.strip():
                    return valor.strip()
    return platform.processor() or "desconhecida"


def obter_info_blas() -> dict:
    """Coleta informações do backend BLAS e threads efetivas observáveis."""
    threads_solicitadas = {var: os.environ.get(var, "não definida") for var in VARS_THREADS_BLAS}
    blas_info = "não observável"
    threads_efetivas: str | list[dict] = "não observável"

    try:
        config = np.show_config(mode="dicts")
        deps = config.get("Build Dependencies", {})
        blas = deps.get("blas", {})
        if blas:
            blas_info = f"{blas.get('name', 'desconhecida')} {blas.get('version', '')}".strip()
    except Exception:
        pass

    try:
        from threadpoolctl import threadpool_info

        pools = [
            {
                "user_api": item.get("user_api"),
                "internal_api": item.get("internal_api"),
                "num_threads": item.get("num_threads"),
            }
            for item in threadpool_info()
        ]
        if pools:
            threads_efetivas = pools
    except Exception:
        pass

    return {
        "blas": blas_info,
        "threads_solicitadas": threads_solicitadas,
        "threads_efetivas": threads_efetivas,
    }


def coletar_ambiente() -> dict:
    """Registra metadados do ambiente de execução para reprodutibilidade."""
    info_blas = obter_info_blas()
    return {
        "os": platform.platform(),
        "cpu": obter_modelo_cpu(),
        "cpu_count_logico": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        **info_blas,
    }


def escolher_tamanho_lote(n_observacoes: int, lote_explicito: int | None, processos: int) -> int:
    """Define lote padrão garantindo ao menos 2 tarefas por processo quando possível."""
    if lote_explicito is not None:
        return lote_explicito
    alvo_tarefas = max(4, processos * 2)
    return max(1, math.ceil(n_observacoes / alvo_tarefas))


def verificar_correcao(resultado: np.ndarray, esperado: np.ndarray, nome_estrategia: str) -> None:
    """Valida forma, dtype, finitude e tolerância numérica fora do cronômetro."""
    if resultado.dtype != np.float64:
        raise AssertionError(f"{nome_estrategia}: dtype esperado float64, obtido {resultado.dtype}.")
    if resultado.shape != esperado.shape:
        raise AssertionError(
            f"{nome_estrategia}: shape esperado {esperado.shape}, obtido {resultado.shape}."
        )
    if not np.isfinite(resultado).all():
        raise AssertionError(f"{nome_estrategia}: saída contém valores não finitos.")
    np.testing.assert_allclose(resultado, esperado, rtol=RTOL, atol=ATOL)


def medir_estrategia(
    fn,
    *,
    aquecimento: int,
    repeticoes: int,
    esperado: np.ndarray,
    nome_estrategia: str,
) -> list[float]:
    """Executa aquecimento, valida correção e mede repetições com perf_counter."""
    for idx in range(aquecimento):
        saida = fn()
        if idx == 0:
            verificar_correcao(saida, esperado, nome_estrategia)

    if aquecimento == 0:
        saida = fn()
        verificar_correcao(saida, esperado, nome_estrategia)

    tempos: list[float] = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        saida = fn()
        fim = time.perf_counter()
        tempos.append(fim - inicio)
    return tempos


def resumir_medicao(
    *,
    conjunto: str,
    tamanho: int,
    estrategia: str,
    processos: int,
    lote: int,
    tarefas: int,
    tempos: list[float],
    threads_solicitadas: str,
    threads_efetivas: str,
) -> dict:
    """Calcula estatísticas de latência e throughput para uma configuração."""
    mediana = statistics.median(tempos)
    minimo = min(tempos)
    maximo = max(tempos)
    return {
        "conjunto": conjunto,
        "tamanho": tamanho,
        "estrategia": estrategia,
        "processos": processos,
        "threads_solicitadas": threads_solicitadas,
        "threads_efetivas": threads_efetivas,
        "lote": lote,
        "tarefas": tarefas,
        "tempos_individuais_s": tempos,
        "mediana_s": mediana,
        "minimo_s": minimo,
        "maximo_s": maximo,
        "dispersao_s": maximo - minimo,
        "latencia_ms": mediana * 1000.0,
        "throughput_obs_s": tamanho / mediana,
        "speedup": None,
        "speedup_base": "vetorizada_1p",
    }


def aplicar_speedup(registros: list[dict]) -> list[dict]:
    """Preenche o speedup de cada registro em relação à base vetorizada_1p do mesmo tamanho."""
    bases = {
        r["tamanho"]: r["mediana_s"]
        for r in registros
        if r["estrategia"] == "vetorizada_1p"
    }
    for r in registros:
        base_s = bases.get(r["tamanho"])
        if base_s is not None and r["mediana_s"] > 0:
            r["speedup"] = base_s / r["mediana_s"]
    return registros


def salvar_csv(registros: list[dict], caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    colunas = [
        "conjunto",
        "tamanho",
        "estrategia",
        "processos",
        "threads_solicitadas",
        "threads_efetivas",
        "lote",
        "tarefas",
        "tempos_individuais_s",
        "mediana_s",
        "minimo_s",
        "maximo_s",
        "dispersao_s",
        "latencia_ms",
        "throughput_obs_s",
        "speedup",
        "speedup_base",
    ]
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=colunas)
        writer.writeheader()
        for r in registros:
            linha = dict(r)
            linha["tempos_individuais_s"] = json.dumps(r["tempos_individuais_s"])
            writer.writerow(linha)


def salvar_json(
    ambiente: dict,
    protocolo: dict,
    registros: list[dict],
    caminho: Path,
    diagnostico_custos: dict | None = None,
) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ambiente": ambiente,
        "protocolo": protocolo,
        "resultados": registros,
    }
    if diagnostico_custos:
        payload["diagnostico_custos"] = diagnostico_custos
    caminho.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def imprimir_tabela(registros: list[dict]) -> None:
    cabecalho = (
        f"{'Conjunto':<8} {'N':>8} {'Estratégia':<18} {'Proc':>4} {'Lote':>6} "
        f"{'Tarefas':>7} {'Mediana(ms)':>12} {'Min-Max(ms)':>19} {'Obs/s':>12} {'Speedup':>8}"
    )
    print(cabecalho)
    print("-" * len(cabecalho))
    for r in registros:
        faixa = f"{r['minimo_s']*1000:.3f}-{r['maximo_s']*1000:.3f}"
        sp = f"{r['speedup']:.3f}x" if r["speedup"] is not None else "n/a"
        print(
            f"{r['conjunto']:<8} {r['tamanho']:>8} {r['estrategia']:<18} {r['processos']:>4} "
            f"{r['lote']:>6} {r['tarefas']:>7} {r['latencia_ms']:>12.3f} {faixa:>19} "
            f"{r['throughput_obs_s']:>12,.0f} {sp:>8}"
        )


def formatar_threads_efetivas(valor) -> str:
    """Serializa observações de threads para uma célula de CSV/JSON."""
    return valor if isinstance(valor, str) else json.dumps(valor, ensure_ascii=False)


def medir_diagnostico_custos(
    modelo,
    entradas: np.ndarray,
    *,
    processos: int,
    lote: int,
    aquecimento: int,
    repeticoes: int,
) -> dict:
    """Isola, com o mesmo protocolo, dois custos que compõem o ciclo paralelo.

    - pool_vazio: cria um Pool spawn (com initializer do modelo), executa tarefas sem
      cálculo (uma por lote) e encerra. Não envia dados de entrada.
    - pickle_ida_volta: serializa e desserializa os lotes em um único processo, sem pipe
      nem processos filhos.
    Os componentes NÃO somam o ciclo completo: não incluem o pipe, o cálculo nos workers
    nem a remontagem do resultado.
    """
    n = len(entradas)
    tarefas = contar_tarefas(n, lote)
    lotes = [np.asarray(entradas[i : i + lote]) for i in range(0, n, lote)]
    ctx = mp.get_context("spawn")

    def pool_vazio() -> None:
        with ctx.Pool(
            processes=processos, initializer=_inicializar_worker, initargs=(modelo,)
        ) as pool:
            pool.map(_tarefa_vazia, range(tarefas), chunksize=1)

    def pickle_ida_volta() -> None:
        for bloco in lotes:
            pickle.loads(pickle.dumps(bloco, protocol=pickle.HIGHEST_PROTOCOL))

    componentes = {}
    for nome, fn in (
        ("pool_vazio", pool_vazio),
        ("pickle_ida_volta", pickle_ida_volta),
    ):
        for _ in range(aquecimento):
            fn()
        tempos = []
        for _ in range(repeticoes):
            inicio = time.perf_counter()
            fn()
            tempos.append(time.perf_counter() - inicio)
        componentes[nome] = {
            "tempos_individuais_s": tempos,
            "mediana_s": statistics.median(tempos),
            "minimo_s": min(tempos),
            "maximo_s": max(tempos),
        }
    return {
        "tamanho": n,
        "processos": processos,
        "lote": lote,
        "tarefas": tarefas,
        "bytes_entrada": int(entradas.nbytes),
        "componentes": componentes,
    }


def executar_benchmark(
    *,
    conjuntos: list[str],
    conjuntos_referencia: list[str],
    aquecimento: int,
    repeticoes: int,
    processos: int,
    tamanho_lote: int | None,
    saida_csv: Path,
    saida_json: Path,
    diagnostico_custos: bool = False,
) -> tuple[dict, list[dict]]:
    if aquecimento < 0 or repeticoes <= 0:
        raise ValueError("aquecimento deve ser >= 0 e repeticoes > 0.")
    if processos <= 0:
        raise ValueError("processos deve ser > 0.")
    if tamanho_lote is not None and tamanho_lote <= 0:
        raise ValueError("tamanho_lote deve ser > 0.")

    ambiente = coletar_ambiente()
    modelo = carregar_modelo()
    threads_solicitadas_str = json.dumps(ambiente["threads_solicitadas"], ensure_ascii=False)
    threads_efetivas_str = "observado no processo principal: " + formatar_threads_efetivas(
        ambiente["threads_efetivas"]
    )
    ambiente["threads_efetivas_workers"] = observar_threads_workers(processos)
    threads_efetivas_paralelo_str = (
        "observado em processos filhos (pool separado, mesma configuração): "
        + formatar_threads_efetivas(ambiente["threads_efetivas_workers"])
    )

    registros: list[dict] = []
    diagnostico: dict[str, dict] = {}
    for nome in conjuntos:
        pasta = BASE / "dados" / nome
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
        n = len(entradas)
        lote_paralelo = escolher_tamanho_lote(n, tamanho_lote, processos)
        tarefas_paralelo = contar_tarefas(n, lote_paralelo)

        if nome in conjuntos_referencia:
            tempos_ref = medir_estrategia(
                lambda: prever_referencia(modelo, entradas),
                aquecimento=aquecimento,
                repeticoes=repeticoes,
                esperado=esperado,
                nome_estrategia="referencia_escalar",
            )
            registros.append(
                resumir_medicao(
                    conjunto=nome,
                    tamanho=n,
                    estrategia="referencia_escalar",
                    processos=1,
                    lote=n,
                    tarefas=1,
                    tempos=tempos_ref,
                    threads_solicitadas=threads_solicitadas_str,
                    threads_efetivas=threads_efetivas_str,
                )
            )

        tempos_vet = medir_estrategia(
            lambda: prever_vetorizado(modelo, entradas),
            aquecimento=aquecimento,
            repeticoes=repeticoes,
            esperado=esperado,
            nome_estrategia="vetorizada_1p",
        )
        registros.append(
            resumir_medicao(
                conjunto=nome,
                tamanho=n,
                estrategia="vetorizada_1p",
                processos=1,
                lote=n,
                tarefas=1,
                tempos=tempos_vet,
                threads_solicitadas=threads_solicitadas_str,
                threads_efetivas=threads_efetivas_str,
            )
        )

        tempos_par = medir_estrategia(
            lambda: prever_paralelo(
                modelo, entradas, processos=processos, tamanho_lote=lote_paralelo
            ),
            aquecimento=aquecimento,
            repeticoes=repeticoes,
            esperado=esperado,
            nome_estrategia="paralela_2p_spawn",
        )
        registros.append(
            resumir_medicao(
                conjunto=nome,
                tamanho=n,
                estrategia="paralela_2p_spawn",
                processos=processos,
                lote=lote_paralelo,
                tarefas=tarefas_paralelo,
                tempos=tempos_par,
                threads_solicitadas=threads_solicitadas_str,
                threads_efetivas=threads_efetivas_paralelo_str,
            )
        )

        if diagnostico_custos:
            diagnostico[nome] = medir_diagnostico_custos(
                modelo,
                entradas,
                processos=processos,
                lote=lote_paralelo,
                aquecimento=aquecimento,
                repeticoes=repeticoes,
            )

    aplicar_speedup(registros)

    protocolo = {
        "relogio": "time.perf_counter",
        "aquecimento": aquecimento,
        "repeticoes": repeticoes,
        "processos_paralelo": processos,
        "metodo_inicio_processos": "spawn",
        "conjuntos": conjuntos,
        "conjuntos_referencia": conjuntos_referencia,
        "fronteira_cronometro": (
            "Modelo e arrays já carregados em RAM antes da medição; validação de correção feita "
            "fora do intervalo cronometrado. Na estratégia paralela, o intervalo inclui criação do "
            "Pool (spawn), inicialização dos processos, envio dos lotes, cálculo, coleta e encerramento."
        ),
    }

    salvar_csv(registros, saida_csv)
    salvar_json(ambiente, protocolo, registros, saida_json, diagnostico or None)
    return ambiente, registros


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conjuntos",
        nargs="+",
        default=list(CONJUNTOS_PADRAO),
        help="Conjuntos em 03-hpc/dados/ a medir.",
    )
    parser.add_argument(
        "--conjuntos-referencia",
        nargs="*",
        default=["pequeno"],
        help="Conjuntos nos quais executar prever_referencia (padrão: apenas pequeno).",
    )
    parser.add_argument("--aquecimento", type=int, default=1)
    parser.add_argument("--repeticoes", type=int, default=5)
    parser.add_argument("--processos", type=int, default=2)
    parser.add_argument(
        "--tamanho-lote",
        type=int,
        default=None,
        help="Tamanho do lote no paralelo; padrão divide em max(4, 2*processos) tarefas.",
    )
    parser.add_argument(
        "--diagnostico-custos",
        action="store_true",
        help="Mede separadamente pool spawn vazio e pickle ida e volta (seção diagnostico_custos no JSON).",
    )
    parser.add_argument("--saida-csv", type=Path, default=RESULTADOS_PADRAO / "benchmark.csv")
    parser.add_argument("--saida-json", type=Path, default=RESULTADOS_PADRAO / "benchmark.json")
    args = parser.parse_args()

    ambiente, registros = executar_benchmark(
        conjuntos=args.conjuntos,
        conjuntos_referencia=args.conjuntos_referencia,
        aquecimento=args.aquecimento,
        repeticoes=args.repeticoes,
        processos=args.processos,
        tamanho_lote=args.tamanho_lote,
        saida_csv=args.saida_csv,
        saida_json=args.saida_json,
        diagnostico_custos=args.diagnostico_custos,
    )
    print(f"Ambiente: {ambiente['os']} | CPU: {ambiente['cpu']} | BLAS: {ambiente['blas']}")
    print()
    imprimir_tabela(registros)
    print()
    print(f"CSV salvo em: {args.saida_csv}")
    print(f"JSON salvo em: {args.saida_json}")


if __name__ == "__main__":
    main()
