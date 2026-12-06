"""Extensões opcionais do Desafio 03: pool reutilizado, 4 processos, RSS (psutil) e fusão y = Xw + b."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import threading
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
import psutil

from benchmark import (
    CONJUNTOS_PADRAO,
    RESULTADOS_PADRAO,
    coletar_ambiente,
    formatar_threads_efetivas,
    medir_estrategia,
    verificar_correcao,
)
from inferencia import (
    contar_tarefas,
    criar_pool_inferencia,
    observar_threads_workers,
    preparar_parametros_afins,
    prever_afim_vetorizado,
    prever_paralelo,
    prever_paralelo_em_pool,
    prever_vetorizado,
)
from mlp import BASE, carregar_modelo


def _somar_rss_arvore_bytes(proc_pai: psutil.Process) -> int:
    """Soma RSS do processo pai e de todos os descendentes vivos (em bytes)."""
    total = 0
    processos = [proc_pai]
    try:
        processos.extend(proc_pai.children(recursive=True))
    except psutil.Error:
        pass
    for proc in processos:
        try:
            total += proc.memory_info().rss
        except psutil.Error:
            pass
    return total


def medir_memoria_rss(
    fn,
    *,
    nome: str,
    intervalo_s: float = 0.005,
    aquecimento: int = 1,
) -> dict:
    """Mede baseline e pico de RSS (pai + filhos) durante uma chamada após aquecimento."""
    for _ in range(aquecimento):
        fn()

    proc_pai = psutil.Process(os.getpid())
    baseline_bytes = _somar_rss_arvore_bytes(proc_pai)
    amostras: list[int] = [baseline_bytes]
    parar = threading.Event()

    def _amostrador() -> None:
        while not parar.is_set():
            amostras.append(_somar_rss_arvore_bytes(proc_pai))
            parar.wait(intervalo_s)

    thread = threading.Thread(target=_amostrador, daemon=True)
    inicio = time.perf_counter()
    thread.start()
    try:
        fn()
    finally:
        parar.set()
        thread.join(timeout=1.0)
        amostras.append(_somar_rss_arvore_bytes(proc_pai))
    duracao_s = time.perf_counter() - inicio

    pico_bytes = max(amostras)
    mb = 1_000_000.0
    return {
        "cenario": nome,
        "duracao_s": duracao_s,
        "intervalo_amostragem_s": intervalo_s,
        "n_amostras": len(amostras),
        "aquecimentos_previos": aquecimento,
        "baseline_rss_bytes": baseline_bytes,
        "pico_rss_bytes": pico_bytes,
        "delta_rss_bytes": pico_bytes - baseline_bytes,
        "baseline_rss_mb": baseline_bytes / mb,
        "pico_rss_mb": pico_bytes / mb,
        "delta_rss_mb": (pico_bytes - baseline_bytes) / mb,
    }


def avaliar_paralelismo_e_lotes(
    *,
    modelo,
    dados_por_conjunto: dict[str, tuple[np.ndarray, np.ndarray]],
    processos_lista: list[int],
    divisores_lote: list[int],
    aquecimento: int,
    repeticoes: int,
    threads_solicitadas_str: str,
    threads_pai_str: str,
    threads_por_processos: dict[int, str],
) -> list[dict]:
    """Compara vetorizada 1p, ciclo completo e pool reutilizado para N processos e lotes."""
    registros: list[dict] = []

    for nome, (entradas, esperado) in dados_por_conjunto.items():
        n = len(entradas)
        tempos_vet = medir_estrategia(
            lambda: prever_vetorizado(modelo, entradas),
            aquecimento=aquecimento,
            repeticoes=repeticoes,
            esperado=esperado,
            nome_estrategia=f"vetorizada_1p:{nome}",
        )
        mediana_vet = statistics.median(tempos_vet)
        registros.append(
            {
                "conjunto": nome,
                "tamanho": n,
                "modo": "vetorizada_1p",
                "processos": 1,
                "lote": n,
                "tarefas": 1,
                "threads_solicitadas": threads_solicitadas_str,
                "threads_efetivas": threads_pai_str,
                "tempos_individuais_s": tempos_vet,
                "mediana_s": mediana_vet,
                "minimo_s": min(tempos_vet),
                "maximo_s": max(tempos_vet),
                "latencia_ms": mediana_vet * 1000.0,
                "throughput_obs_s": n / mediana_vet,
                "speedup_vs_vetorizada_1p": 1.0,
            }
        )

        lotes_unicos: list[int] = []
        for div in divisores_lote:
            lote = max(1, math.ceil(n / div))
            if lote not in lotes_unicos:
                lotes_unicos.append(lote)

        for n_proc in processos_lista:
            threads_filhos_str = threads_por_processos[n_proc]
            for lote in lotes_unicos:
                tarefas = contar_tarefas(n, lote)
                tempos_comp = medir_estrategia(
                    lambda: prever_paralelo(modelo, entradas, processos=n_proc, tamanho_lote=lote),
                    aquecimento=aquecimento,
                    repeticoes=repeticoes,
                    esperado=esperado,
                    nome_estrategia=f"completo_{n_proc}p:{nome}:{lote}",
                )
                mediana_comp = statistics.median(tempos_comp)
                registros.append(
                    {
                        "conjunto": nome,
                        "tamanho": n,
                        "modo": "ciclo_completo_spawn",
                        "processos": n_proc,
                        "lote": lote,
                        "tarefas": tarefas,
                        "threads_solicitadas": threads_solicitadas_str,
                        "threads_efetivas": threads_filhos_str,
                        "tempos_individuais_s": tempos_comp,
                        "mediana_s": mediana_comp,
                        "minimo_s": min(tempos_comp),
                        "maximo_s": max(tempos_comp),
                        "latencia_ms": mediana_comp * 1000.0,
                        "throughput_obs_s": n / mediana_comp,
                        "speedup_vs_vetorizada_1p": mediana_vet / mediana_comp,
                    }
                )

                with criar_pool_inferencia(modelo, processos=n_proc) as pool:
                    tempos_reuso = medir_estrategia(
                        lambda: prever_paralelo_em_pool(
                            pool, modelo, entradas, tamanho_lote=lote
                        ),
                        aquecimento=aquecimento,
                        repeticoes=repeticoes,
                        esperado=esperado,
                        nome_estrategia=f"pool_reutilizado_{n_proc}p:{nome}:{lote}",
                    )
                mediana_reuso = statistics.median(tempos_reuso)
                registros.append(
                    {
                        "conjunto": nome,
                        "tamanho": n,
                        "modo": "pool_reutilizado",
                        "processos": n_proc,
                        "lote": lote,
                        "tarefas": tarefas,
                        "threads_solicitadas": threads_solicitadas_str,
                        "threads_efetivas": threads_filhos_str,
                        "tempos_individuais_s": tempos_reuso,
                        "mediana_s": mediana_reuso,
                        "minimo_s": min(tempos_reuso),
                        "maximo_s": max(tempos_reuso),
                        "latencia_ms": mediana_reuso * 1000.0,
                        "throughput_obs_s": n / mediana_reuso,
                        "speedup_vs_vetorizada_1p": mediana_vet / mediana_reuso,
                    }
                )
    return registros


def avaliar_fusao_afim(
    *,
    modelo,
    dados_por_conjunto: dict[str, tuple[np.ndarray, np.ndarray]],
    aquecimento: int,
    repeticoes: int,
) -> dict:
    """Avalia y = Xw + b separadamente, com custo de preparo e ponto de amortização."""
    for _ in range(aquecimento):
        w_efetivo, b_efetivo = preparar_parametros_afins(modelo)

    tempos_preparo: list[float] = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        w_efetivo, b_efetivo = preparar_parametros_afins(modelo)
        tempos_preparo.append(time.perf_counter() - inicio)
    mediana_preparo_s = statistics.median(tempos_preparo)

    comparacoes: list[dict] = []
    for nome, (entradas, esperado) in dados_por_conjunto.items():
        n = len(entradas)
        tempos_2c = medir_estrategia(
            lambda: prever_vetorizado(modelo, entradas),
            aquecimento=aquecimento,
            repeticoes=repeticoes,
            esperado=esperado,
            nome_estrategia=f"2_camadas:{nome}",
        )
        tempos_afim = medir_estrategia(
            lambda: prever_afim_vetorizado(
                modelo, entradas, w_efetivo=w_efetivo, b_efetivo=b_efetivo
            ),
            aquecimento=aquecimento,
            repeticoes=repeticoes,
            esperado=esperado,
            nome_estrategia=f"afim_fundida:{nome}",
        )
        mediana_2c = statistics.median(tempos_2c)
        mediana_afim = statistics.median(tempos_afim)
        economia_por_inf_s = mediana_2c - mediana_afim
        inferencias_amortizacao = (
            math.ceil(mediana_preparo_s / economia_por_inf_s)
            if economia_por_inf_s > 0
            else None
        )
        comparacoes.append(
            {
                "conjunto": nome,
                "tamanho": n,
                "mediana_2_camadas_ms": mediana_2c * 1000.0,
                "mediana_afim_ms": mediana_afim * 1000.0,
                "speedup_fusao_sobre_2_camadas": mediana_2c / mediana_afim,
                "economia_por_inferencia_ms": economia_por_inf_s * 1000.0,
                "inferencias_para_amortizar_preparo": inferencias_amortizacao,
                "tempos_2_camadas_s": tempos_2c,
                "tempos_afim_s": tempos_afim,
            }
        )

    return {
        "preparo_parametros_afins": {
            "tempos_individuais_s": tempos_preparo,
            "mediana_ms": mediana_preparo_s * 1000.0,
            "minimo_ms": min(tempos_preparo) * 1000.0,
            "maximo_ms": max(tempos_preparo) * 1000.0,
        },
        "comparacoes": comparacoes,
    }


def salvar_csv_extensoes(registros: list[dict], caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    colunas = [
        "conjunto",
        "tamanho",
        "modo",
        "processos",
        "lote",
        "tarefas",
        "threads_solicitadas",
        "threads_efetivas",
        "tempos_individuais_s",
        "mediana_s",
        "minimo_s",
        "maximo_s",
        "latencia_ms",
        "throughput_obs_s",
        "speedup_vs_vetorizada_1p",
    ]
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=colunas)
        writer.writeheader()
        for r in registros:
            linha = dict(r)
            linha["tempos_individuais_s"] = json.dumps(r["tempos_individuais_s"])
            writer.writerow(linha)


def executar_extensoes(
    *,
    conjuntos: list[str],
    processos_lista: list[int],
    divisores_lote: list[int],
    aquecimento: int,
    repeticoes: int,
    conjunto_memoria: str,
    intervalo_rss_s: float,
    saida_csv: Path,
    saida_json: Path,
) -> dict:
    if aquecimento < 0 or repeticoes <= 0:
        raise ValueError("aquecimento deve ser >= 0 e repeticoes > 0.")
    if any(p <= 0 for p in processos_lista):
        raise ValueError("Todos os valores em processos_lista devem ser positivos.")
    if any(d <= 0 for d in divisores_lote):
        raise ValueError("Todos os divisores de lote devem ser positivos.")

    ambiente = coletar_ambiente()
    modelo = carregar_modelo()
    threads_solicitadas_str = json.dumps(ambiente["threads_solicitadas"], ensure_ascii=False)
    threads_pai_str = "observado no processo principal: " + formatar_threads_efetivas(
        ambiente["threads_efetivas"]
    )
    threads_por_processos: dict[int, str] = {}
    ambiente["threads_efetivas_workers_por_n_processos"] = {}
    for n_proc in processos_lista:
        obs = observar_threads_workers(n_proc)
        ambiente["threads_efetivas_workers_por_n_processos"][str(n_proc)] = obs
        threads_por_processos[n_proc] = (
            "observado em processos filhos (pool separado, mesma configuração): "
            + formatar_threads_efetivas(obs)
        )

    dados_por_conjunto: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nome in conjuntos:
        pasta = BASE / "dados" / nome
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
        dados_por_conjunto[nome] = (entradas, esperado)

    registros = avaliar_paralelismo_e_lotes(
        modelo=modelo,
        dados_por_conjunto=dados_por_conjunto,
        processos_lista=processos_lista,
        divisores_lote=divisores_lote,
        aquecimento=aquecimento,
        repeticoes=repeticoes,
        threads_solicitadas_str=threads_solicitadas_str,
        threads_pai_str=threads_pai_str,
        threads_por_processos=threads_por_processos,
    )

    if conjunto_memoria not in dados_por_conjunto:
        pasta = BASE / "dados" / conjunto_memoria
        entradas_mem = np.load(pasta / "entradas.npy", allow_pickle=False)
        esperado_mem = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
    else:
        entradas_mem, esperado_mem = dados_por_conjunto[conjunto_memoria]

    verificar_correcao(prever_vetorizado(modelo, entradas_mem), esperado_mem, "memoria_check")
    lote_2p = max(1, math.ceil(len(entradas_mem) / 4))
    lote_4p = max(1, math.ceil(len(entradas_mem) / 8))

    cenarios_memoria = [
        medir_memoria_rss(
            lambda: prever_vetorizado(modelo, entradas_mem),
            nome=f"vetorizada_1p ({conjunto_memoria})",
            intervalo_s=intervalo_rss_s,
            aquecimento=max(1, aquecimento),
        ),
        medir_memoria_rss(
            lambda: prever_paralelo(modelo, entradas_mem, processos=2, tamanho_lote=lote_2p),
            nome=f"ciclo_completo_2p_lote_{lote_2p} ({conjunto_memoria})",
            intervalo_s=intervalo_rss_s,
            aquecimento=max(1, aquecimento),
        ),
        medir_memoria_rss(
            lambda: prever_paralelo(modelo, entradas_mem, processos=4, tamanho_lote=lote_4p),
            nome=f"ciclo_completo_4p_lote_{lote_4p} ({conjunto_memoria})",
            intervalo_s=intervalo_rss_s,
            aquecimento=max(1, aquecimento),
        ),
    ]
    with criar_pool_inferencia(modelo, processos=2) as pool_mem:
        cenarios_memoria.append(
            medir_memoria_rss(
                lambda: prever_paralelo_em_pool(pool_mem, modelo, entradas_mem, tamanho_lote=lote_2p),
                nome=f"pool_reutilizado_2p_lote_{lote_2p} ({conjunto_memoria})",
                intervalo_s=intervalo_rss_s,
                aquecimento=max(1, aquecimento),
            )
        )

    fusao_afim = avaliar_fusao_afim(
        modelo=modelo,
        dados_por_conjunto=dados_por_conjunto,
        aquecimento=aquecimento,
        repeticoes=repeticoes,
    )

    payload = {
        "ambiente": ambiente,
        "protocolo": {
            "relogio": "time.perf_counter",
            "aquecimento": aquecimento,
            "repeticoes": repeticoes,
            "processos_testados": processos_lista,
            "divisores_lote": divisores_lote,
            "ressalvas_memoria": [
                "A soma RSS de pai e filhos pode contar páginas compartilhadas mais de uma vez.",
                "Picos curtos abaixo do intervalo de amostragem podem escapar.",
                "Alocadores de memória podem reter páginas entre chamadas.",
                "Todos os cenários usam o mesmo histórico de aquecimento prévio; não interpretar o total como memória exclusiva do cálculo.",
            ],
        },
        "paralelismo_e_lotes": registros,
        "memoria_rss": cenarios_memoria,
        "fusao_afim": fusao_afim,
    }

    salvar_csv_extensoes(registros, saida_csv)
    saida_json.parent.mkdir(parents=True, exist_ok=True)
    saida_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conjuntos", nargs="+", default=list(CONJUNTOS_PADRAO))
    parser.add_argument("--processos", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--divisores-lote", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--aquecimento", type=int, default=1)
    parser.add_argument("--repeticoes", type=int, default=5)
    parser.add_argument("--conjunto-memoria", default="grande")
    parser.add_argument("--intervalo-rss-s", type=float, default=0.005)
    parser.add_argument("--saida-csv", type=Path, default=RESULTADOS_PADRAO / "extensoes.csv")
    parser.add_argument("--saida-json", type=Path, default=RESULTADOS_PADRAO / "extensoes.json")
    args = parser.parse_args()

    payload = executar_extensoes(
        conjuntos=args.conjuntos,
        processos_lista=args.processos,
        divisores_lote=args.divisores_lote,
        aquecimento=args.aquecimento,
        repeticoes=args.repeticoes,
        conjunto_memoria=args.conjunto_memoria,
        intervalo_rss_s=args.intervalo_rss_s,
        saida_csv=args.saida_csv,
        saida_json=args.saida_json,
    )

    print("=== Paralelismo e Lotes (Ciclo Completo vs Pool Reutilizado) ===")
    for r in payload["paralelismo_e_lotes"]:
        print(
            f"{r['conjunto']:<8} {r['modo']:<22} proc={r['processos']} lote={r['lote']:<6} "
            f"tarefas={r['tarefas']:<2} mediana={r['latencia_ms']:>8.3f} ms "
            f"speedup={r['speedup_vs_vetorizada_1p']:.3f}x"
        )

    print("\n=== Memória RSS (pai + filhos) ===")
    for m in payload["memoria_rss"]:
        print(
            f"{m['cenario']:<45} base={m['baseline_rss_mb']:.1f} MB "
            f"pico={m['pico_rss_mb']:.1f} MB delta={m['delta_rss_mb']:.1f} MB "
            f"amostras={m['n_amostras']}"
        )

    print("\n=== Fusão Algébrica y = Xw + b ===")
    prep = payload["fusao_afim"]["preparo_parametros_afins"]
    print(f"Preparo (w, b): mediana={prep['mediana_ms']:.4f} ms")
    for c in payload["fusao_afim"]["comparacoes"]:
        print(
            f"{c['conjunto']:<8} 2c={c['mediana_2_camadas_ms']:.3f} ms "
            f"afim={c['mediana_afim_ms']:.3f} ms "
            f"ganho={c['speedup_fusao_sobre_2_camadas']:.2f}x "
            f"amortizacao={c['inferencias_para_amortizar_preparo']}"
        )


if __name__ == "__main__":
    main()
