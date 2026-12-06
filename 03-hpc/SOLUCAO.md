# Guia da Solução — Desafio 03 (Inferência e Paralelização em CPU)

Este documento descreve os arquivos criados para a solução, os parâmetros disponíveis e os comandos para reproduzir os testes e o benchmark a partir da raiz do repositório. Os arquivos originais do kit (incluindo `README.md` e `03-hpc/README.md`) foram preservados intactos conforme `MANIFESTO.json`.

---

## 1. Mapa dos arquivos da solução

| Arquivo | Papel |
| --- | --- |
| `03-hpc/inferencia.py` | Funções reutilizáveis `prever_vetorizado`, `prever_paralelo` (`spawn`, 2 processos por padrão), `contar_tarefas` e `observar_threads_workers`. |
| `03-hpc/benchmark.py` | Script reproduzível de benchmark (`time.perf_counter`, controle de threads BLAS, validação numérica, exportação CSV/JSON e diagnóstico opcional de custos). |
| `03-hpc/test_inferencia.py` | Testes de correção da inferência vetorizada, paralela e referência escalar (`rtol=1e-10`, `atol=1e-10`, `n=1`, lote final incompleto, ordem e entradas inválidas). |
| `03-hpc/test_benchmark.py` | Testes unitários e de integração das métricas, observação de threads nos workers, diagnóstico de custos e geração de CSV/JSON. |
| `03-hpc/resultados/benchmark.csv` | Tabela consolidada das medições oficiais (9 linhas: 3 estratégias × 3 tamanhos). |
| `03-hpc/resultados/benchmark.json` | Registro completo com ambiente, threads observadas no pai e nos filhos, protocolo, tempos individuais e seção `diagnostico_custos`. |
| `03-hpc/RELATORIO.md` | Relatório técnico (até 2 páginas) com ambiente, protocolo, tabela comparativa, análise (medido vs. hipótese), recomendação e limitações. |
| `DECISOES.md` | Histórico das decisões técnicas e suas justificativas ao longo do desenvolvimento. |

---

## 2. Preparação do ambiente e geração dos dados

Execute os comandos a partir da raiz do repositório (onde estão `pyproject.toml` e `uv.lock`):

```bash
uv sync --frozen
uv run --frozen python 03-hpc/exemplo.py
```

Para recriar os três conjuntos do benchmark com a mesma semente (`2027`):

```bash
uv run --frozen python 03-hpc/gerar_entradas.py --rows 1000 --seed 2027 --output 03-hpc/dados/pequeno
uv run --frozen python 03-hpc/gerar_entradas.py --rows 10000 --seed 2027 --output 03-hpc/dados/medio
uv run --frozen python 03-hpc/gerar_entradas.py --rows 100000 --seed 2027 --output 03-hpc/dados/grande
```

---

## 3. Execução dos testes

Executa os 24 testes (`test_hpc.py` do kit + `test_inferencia.py` + `test_benchmark.py`) com 1 thread BLAS por processo:

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v
```

---

## 4. Execução do benchmark e parâmetros

### Comando oficial (reproduz `benchmark.csv` e `benchmark.json`)

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/benchmark.py \
  --conjuntos-referencia pequeno medio grande \
  --aquecimento 1 \
  --repeticoes 5 \
  --diagnostico-custos
```

*(A referência escalar em `grande` leva cerca de 2 minutos para 1 aquecimento + 5 repetições. Para uma rodada rápida, omita `--conjuntos-referencia` para medir a escalar apenas em `pequeno`.)*

### Parâmetros de `03-hpc/benchmark.py`

| Parâmetro | Padrão | Descrição |
| --- | --- | --- |
| `--conjuntos` | `pequeno medio grande` | Conjuntos em `03-hpc/dados/` a medir. |
| `--conjuntos-referencia` | `pequeno` | Conjuntos onde `prever_referencia` (escalar) é executada. Passe vazio (`--conjuntos-referencia`) para pular. |
| `--aquecimento` | `1` | Número de execuções de aquecimento antes das repetições cronometradas. |
| `--repeticoes` | `5` | Número de repetições cronometradas por configuração. |
| `--processos` | `2` | Número de processos workers na estratégia paralela (`spawn`). |
| `--tamanho-lote` | automático | Tamanho do lote no paralelo; quando omitido, divide em `max(4, 2 * processos)` tarefas (`ceil(n / lote)`). |
| `--diagnostico-custos` | desligado | Quando ativo, mede `pool_vazio` e `pickle_ida_volta` e grava em `diagnostico_custos` no JSON. |
| `--saida-csv` | `03-hpc/resultados/benchmark.csv` | Caminho do arquivo CSV de saída. |
| `--saida-json` | `03-hpc/resultados/benchmark.json` | Caminho do arquivo JSON de saída. |

---

## 5. Uso programático da função de inferência

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("03-hpc").resolve()))

import numpy as np
from inferencia import contar_tarefas, prever_paralelo, prever_vetorizado
from mlp import carregar_modelo

modelo = carregar_modelo()
entradas = np.load("03-hpc/dados/pequeno/entradas.npy", allow_pickle=False)

y_vet = prever_vetorizado(modelo, entradas)
y_par = prever_paralelo(modelo, entradas, processos=2, tamanho_lote=250)
print("Tarefas:", contar_tarefas(len(entradas), 250))
```
