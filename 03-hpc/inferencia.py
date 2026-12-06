"""Funções reutilizáveis de inferência em CPU para o MLP linear."""

import math
import multiprocessing as mp
import os

import numpy as np

from mlp import MLP, validar_entradas


_MODELO_WORKER: MLP | None = None


def _calcular_sem_validacao(modelo: MLP, entradas: np.ndarray) -> np.ndarray:
    """Núcleo das duas camadas afins; a validação é feita uma única vez pelo chamador."""
    ocultos = np.dot(entradas, modelo.W1) + modelo.b1
    return np.dot(ocultos, modelo.W2) + modelo.b2


def _info_threads_local() -> list[dict] | str:
    """Threads de BLAS observadas no processo atual via threadpoolctl."""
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
        return pools if pools else "não observável"
    except Exception:
        return "não observável"


def _observar_threads_worker(_: int) -> tuple[int, list[dict] | str]:
    """Executa no filho: devolve (pid, threads de BLAS observadas nele)."""
    return os.getpid(), _info_threads_local()


def observar_threads_workers(processos: int = 2) -> dict:
    """Observa as threads de BLAS dentro de processos filhos criados com spawn.

    Usa um pool separado, com a mesma configuração e o mesmo ambiente da inferência,
    para não interferir nos tempos medidos. Retorna os PIDs efetivamente observados.
    """
    if processos <= 0:
        raise ValueError("processos deve ser positivo.")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processos) as pool:
        observacoes = pool.map(_observar_threads_worker, range(processos * 4), chunksize=1)
    por_pid = {pid: info for pid, info in observacoes}
    return {"pids_observados": len(por_pid), "processos": por_pid}


def _tarefa_vazia(valor: int) -> int:
    """Tarefa sem cálculo, usada para isolar o custo fixo do pool."""
    return valor


def _inicializar_worker(modelo: MLP) -> None:
    """Armazena os pesos do modelo no processo filho após criação via spawn."""
    global _MODELO_WORKER
    _MODELO_WORKER = modelo


def _executar_lote(tarefa: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
    """Executa inferência em um lote no nível do módulo (compatível com spawn)."""
    if _MODELO_WORKER is None:
        raise RuntimeError("Worker não inicializado com o modelo.")
    inicio, lote = tarefa
    return inicio, _calcular_sem_validacao(_MODELO_WORKER, lote)


def contar_tarefas(n_observacoes: int, tamanho_lote: int) -> int:
    """Calcula a quantidade de tarefas geradas para um total de linhas e lote."""
    if n_observacoes <= 0:
        raise ValueError("n_observacoes deve ser positivo.")
    if tamanho_lote <= 0:
        raise ValueError("tamanho_lote deve ser positivo.")
    return math.ceil(n_observacoes / tamanho_lote)


def prever_vetorizado(modelo: MLP, entradas: np.ndarray) -> np.ndarray:
    """Executa inferência vetorizada das duas camadas afins em um único processo.

    Preserva dtype float64, forma (n, outputs) e a ordem das observações.
    """
    entradas_validadas = validar_entradas(modelo, entradas)
    if len(entradas_validadas) == 0:
        raise ValueError("As entradas devem conter ao menos uma observação.")
    return _calcular_sem_validacao(modelo, entradas_validadas)


def _executar_em_pool(
    pool,
    modelo: MLP,
    entradas_validadas: np.ndarray,
    tamanho_lote: int,
) -> np.ndarray:
    """Particiona entradas validadas em lotes, executa no pool e recompõe em ordem."""
    n_observacoes = len(entradas_validadas)
    tarefas = [
        (inicio, np.asarray(entradas_validadas[inicio : min(inicio + tamanho_lote, n_observacoes)]))
        for inicio in range(0, n_observacoes, tamanho_lote)
    ]
    resultados = pool.map(_executar_lote, tarefas)
    saidas = np.empty((n_observacoes, modelo.outputs), dtype=np.float64)
    for inicio, bloco in resultados:
        saidas[inicio : inicio + len(bloco)] = bloco
    return saidas


def criar_pool_inferencia(modelo: MLP, *, processos: int = 2):
    """Cria um Pool spawn já inicializado com os pesos do modelo para reutilização."""
    if processos <= 0:
        raise ValueError("processos deve ser positivo.")
    ctx = mp.get_context("spawn")
    return ctx.Pool(
        processes=processos,
        initializer=_inicializar_worker,
        initargs=(modelo,),
    )


def prever_paralelo_em_pool(
    pool,
    modelo: MLP,
    entradas: np.ndarray,
    *,
    tamanho_lote: int = 4096,
) -> np.ndarray:
    """Executa inferência paralela reutilizando um Pool spawn previamente inicializado."""
    if tamanho_lote <= 0:
        raise ValueError("tamanho_lote deve ser positivo.")
    entradas_validadas = validar_entradas(modelo, entradas)
    if len(entradas_validadas) == 0:
        raise ValueError("As entradas devem conter ao menos uma observação.")
    return _executar_em_pool(pool, modelo, entradas_validadas, tamanho_lote)


def prever_paralelo(
    modelo: MLP,
    entradas: np.ndarray,
    *,
    processos: int = 2,
    tamanho_lote: int = 4096,
) -> np.ndarray:
    """Executa inferência paralela particionada em lotes usando multiprocessing 'spawn'.

    Pesos são enviados uma vez por processo na inicialização do pool; cada lote de
    entradas é copiado/serializado via IPC para o worker e recombinado na ordem
    original pelo índice inicial da fatia.
    """
    if processos <= 0:
        raise ValueError("processos deve ser positivo.")
    if tamanho_lote <= 0:
        raise ValueError("tamanho_lote deve ser positivo.")

    entradas_validadas = validar_entradas(modelo, entradas)
    if len(entradas_validadas) == 0:
        raise ValueError("As entradas devem conter ao menos uma observação.")

    with criar_pool_inferencia(modelo, processos=processos) as pool:
        return _executar_em_pool(pool, modelo, entradas_validadas, tamanho_lote)


def preparar_parametros_afins(modelo: MLP) -> tuple[np.ndarray, np.ndarray]:
    """Funde as duas camadas afins sem ativação não linear em (w, b) equivalentes."""
    w_efetivo = np.dot(modelo.W1, modelo.W2)
    b_efetivo = np.dot(modelo.b1, modelo.W2) + modelo.b2
    return w_efetivo, b_efetivo


def prever_afim_vetorizado(
    modelo: MLP,
    entradas: np.ndarray,
    *,
    w_efetivo: np.ndarray,
    b_efetivo: np.ndarray,
) -> np.ndarray:
    """Executa inferência vetorizada usando a forma fundida y = Xw + b."""
    entradas_validadas = validar_entradas(modelo, entradas)
    if len(entradas_validadas) == 0:
        raise ValueError("As entradas devem conter ao menos uma observação.")
    return np.dot(entradas_validadas, w_efetivo) + b_efetivo
