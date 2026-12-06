# Desafio 03 — Inferência e Paralelização em CPU (`CloudWalk × IMPA Tech`)

## 1. Overview

Este repositório contém a solução do **Desafio 03 — Inferência e paralelização em CPU** (pasta [`03-hpc/`](03-hpc/)), parte do processo seletivo *Internship in HPC, MLOps and AI Research*.

O projeto avalia, para o MLP linear fornecido (`64 → 32 → 1`, `float64`, ativação identidade), quando o paralelismo em CPU com `2` processos (`spawn`) compensa frente à execução vetorizada em `1` processo e à referência escalar em Python puro, garantindo equivalência numérica (`rtol=1e-10`, `atol=1e-10`) e medição reproduzível.

- **Enunciado original:** [`03-hpc/README.md`](03-hpc/README.md)
- **Guia detalhado e parâmetros da solução:** [`03-hpc/SOLUCAO.md`](03-hpc/SOLUCAO.md)
- **Relatório técnico (até 2 páginas):** [`03-hpc/RELATORIO.md`](03-hpc/RELATORIO.md) ([PDF](03-hpc/RELATORIO.pdf))
- **Extensões opcionais:** [`03-hpc/EXTENSOES.md`](03-hpc/EXTENSOES.md)
- **Resultados medidos:** [`03-hpc/resultados/benchmark.csv`](03-hpc/resultados/benchmark.csv) e [`03-hpc/resultados/benchmark.json`](03-hpc/resultados/benchmark.json)
- **Registro de decisões:** [`DECISOES.md`](DECISOES.md)

### Resumo visual dos resultados

![Latência mediana por estratégia](03-hpc/resultados/fig_latencia.png)

![Decomposição de custos em 100.000 linhas](03-hpc/resultados/fig_custos.png)

*(Regeneráveis a partir dos JSONs oficiais via `uv run --frozen python 03-hpc/gerar_graficos.py`.)*

---

## 2. Architecture

Os componentes originais do kit (`mlp.py`, `modelo/`, `dados/exemplo/`, geradores e `test_hpc.py`) foram preservados intactos; a solução desacopla o motor de inferência (`inferencia.py`) e a instrumentação de benchmark (`benchmark.py`):

```text
03-hpc/modelo/modelo.npz + 03-hpc/dados/{pequeno,medio,grande}/entradas.npy
        │
        ▼
  03-hpc/mlp.py  (carregar_modelo, validar_entradas, prever_referencia)
        │
        ▼
  03-hpc/inferencia.py
   ├── prever_vetorizado(modelo, X)       ──▶ 1 processo, BLAS (num_threads=1)
   └── prever_paralelo(modelo, X, 2p)     ──▶ mp.get_context("spawn")
                                                ├── initializer: envia pesos 1x/worker
                                                ├── Pool.map: fatias (ceil(n/lote)) via IPC
                                                └── recompõe saídas (n, 1) em ordem
        │
        ▼
  03-hpc/benchmark.py  (time.perf_counter, threadpoolctl, --diagnostico-custos)
        │
        ▼
  03-hpc/resultados/{benchmark.csv, benchmark.json} ──▶ 03-hpc/RELATORIO.md
```

---

## 3. How to Run

### Pré-requisitos e ambiente (`uv`)

Python `3.12` e todas as dependências estão fixados em [`pyproject.toml`](pyproject.toml) e [`uv.lock`](uv.lock). A partir da raiz do repositório:

```bash
uv sync --frozen
```

Para controlar o paralelismo nativo da BLAS (1 thread por processo, definido antes de importar NumPy e criar processos filhos via `spawn`), execute sempre com:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

### Verificar integridade e rodar os 24 testes

```bash
uv run --frozen python 03-hpc/exemplo.py
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v
```

---

## 4. Demo Guide

### Demonstração rápida (~3 segundos)

Valida o kit, roda toda a suíte de 24 testes e executa o fluxo ponta a ponta no conjunto `pequeno` (`1.000` linhas) gravando saída temporária sem sobrescrever os resultados oficiais:

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v && \
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/benchmark.py --conjuntos pequeno --aquecimento 1 --repeticoes 2 --diagnostico-custos --saida-csv /tmp/demo.csv --saida-json /tmp/demo.json
```

### Reprodução oficial completa (~2 min 30 s)

Reproduz integralmente os arquivos [`03-hpc/resultados/benchmark.csv`](03-hpc/resultados/benchmark.csv) e [`03-hpc/resultados/benchmark.json`](03-hpc/resultados/benchmark.json) (incluindo referência escalar nos 3 tamanhos e diagnóstico de custos):

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/benchmark.py --conjuntos-referencia pequeno medio grande --aquecimento 1 --repeticoes 5 --diagnostico-custos
```

Mais detalhes de parâmetros CLI e regeneração dos dados estão em [`03-hpc/SOLUCAO.md`](03-hpc/SOLUCAO.md). `MANIFESTO.json` mantém o SHA-256 dos arquivos originais do kit.
