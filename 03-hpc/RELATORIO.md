# Relatório Técnico — Desafio 03: Inferência e Paralelização em CPU

## 1. Ambiente e Configuração

- **Sistema Operacional:** `Linux-7.0.0-44-generic-x86_64-desconhecido-with-glibc2.43`
- **CPU:** `13th Gen Intel(R) Core(TM) i9-13900K` (32 núcleos lógicos)
- **Runtime:** Python `3.12.16` | NumPy `2.2.6` | BLAS `scipy-openblas 0.3.29` (via `uv.lock`)
- **Threads BLAS:** solicitadas `1` (`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` definidas antes de importar NumPy); efetiva observada via `threadpoolctl`: `openblas` com `num_threads=1`.

## 2. Protocolo de Medição e Correção

- **Modelo e dados:** MLP linear fornecido (`64 → 32 → 1`, `float64`, ativação identidade) e conjuntos sintéticos gerados com semente `2027` (`pequeno`: 1.000; `medio`: 10.000; `grande`: 100.000 linhas).
- **Correção:** todas as estratégias foram validadas contra `saidas_esperadas.npy` com `rtol=1e-10` e `atol=1e-10`, conferindo forma `(n, 1)`, `dtype=float64`, finitude e ordem das observações (`21/21` testes passando em `test_hpc.py`, `test_inferencia.py` e `test_benchmark.py`).
- **Fronteira do cronômetro (`time.perf_counter`):** modelo e arrays são carregados em RAM e validados **fora** do intervalo medido. Cada configuração executou **1 aquecimento e 5 repetições**. Na estratégia `paralela_2p_spawn`, o cronômetro cobre o **ciclo completo**: criação do `Pool` (`spawn`), envio único dos pesos via `initializer`, particionamento em 4 tarefas (`ceil(n / lote)`), envio/serialização dos lotes por IPC, cálculo, coleta em ordem e encerramento dos processos.
- **Referência escalar (`prever_referencia`):** medida no conjunto `pequeno` (~200 ms por execução) e omitida nos conjuntos `medio` e `grande` para evitar custo repetitivo proibitivo, sem extrapolar medições não realizadas.

## 3. Resultados Experimentais

Os registros completos constam em `03-hpc/resultados/benchmark.csv` e `03-hpc/resultados/benchmark.json`. A base do *speedup* é `vetorizada_1p` no mesmo tamanho `N`.

| Conjunto | N | Estratégia | Proc | Lote | Tarefas | Mediana (ms) | Mín–Máx (ms) | Throughput (obs/s) | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `pequeno` | 1.000 | `referencia_escalar` | 1 | 1.000 | 1 | 199,094 | 198,785–202,664 | 5.023 | 0,001x |
| `pequeno` | 1.000 | `vetorizada_1p` | 1 | 1.000 | 1 | 0,166 | 0,162–0,206 | 6.032.637 | 1,000x |
| `pequeno` | 1.000 | `paralela_2p_spawn` | 2 | 250 | 4 | 66,053 | 65,433–71,112 | 15.139 | 0,003x |
| `medio` | 10.000 | `vetorizada_1p` | 1 | 10.000 | 1 | 1,871 | 1,734–3,769 | 5.344.593 | 1,000x |
| `medio` | 10.000 | `paralela_2p_spawn` | 2 | 2.500 | 4 | 69,376 | 68,589–74,160 | 144.143 | 0,027x |
| `grande` | 100.000 | `vetorizada_1p` | 1 | 100.000 | 1 | 22,179 | 19,971–23,012 | 4.508.839 | 1,000x |
| `grande` | 100.000 | `paralela_2p_spawn` | 2 | 25.000 | 4 | 123,272 | 111,851–126,794 | 811.211 | 0,180x |

## 4. Análise de Desempenho e Custos

1. **Ganho da vetorização:** substituir loops Python (`referencia_escalar`) por multiplicação de matrizes em BLAS (`vetorizada_1p`) reduziu a mediana de `199,094 ms` para `0,166 ms` em `1.000` linhas (~`1.200×` mais rápida), eliminando o *overhead* de interpretação por elemento e aproveitando instruções SIMD em arrays contíguos.
2. **Por que 2 processos (`spawn`) foram mais lentos:** em todos os volumes testados, `paralela_2p_spawn` ficou abaixo de `1,0x` (`0,003x` a `0,180x`).
   - **Evidência medida:** mesmo com apenas `1.000` linhas (`0,512 MB` de entrada), o ciclo paralelo já custa `66,053 ms` contra `0,166 ms` da versão vetorizada. De `1.000` para `10.000` linhas (`10×` mais dados), o tempo paralelo sobe apenas `3,323 ms` (`66,053 ms → 69,376 ms`). Já de `10.000` para `100.000` linhas (`51,2 MB` de entrada), o tempo sobe `53,896 ms` (`69,376 ms → 123,272 ms`), enquanto o cálculo em 1 processo leva `22,179 ms`.
   - **Hipótese explicativa:** o piso inicial de ~66 ms decorre do custo fixo de criar dois novos processos Python via `spawn` (inicialização do interpretador e importação de NumPy/OpenBLAS em cada filho) e encerrar o `Pool`. O salto adicional de ~54 ms em `100.000` linhas reflete a serialização (*pickle*) e cópia de `51,2 MB` de entradas via *pipes* IPC entre processo pai e filhos, superando o ganho de dividir `~22 ms` de álgebra linear por 2.

## 5. Recomendação e Limitações

- **Estratégia recomendada:** utilizar **`vetorizada_1p`** para os três tamanhos avaliados (`1.000`, `10.000` e `100.000` linhas). Para uma rede pequena (`64 → 32 → 1`, 2.113 parâmetros), a operação é leve demais em BLAS para amortizar criação de processos e IPC.
- **Limitações:** (a) medições realizadas com dados já residentes em RAM (não isolam efeitos de leitura em disco ou *page cache* de `mmap`); (b) o protocolo padrão recria o `Pool` a cada inferência (não avalia *pool* persistente nem memória compartilhada `shared_memory`); (c) paralelismo com `spawn` tenderia a compensar apenas se o *pool* fosse reutilizado com memória compartilhada ou se o custo computacional por linha fosse ordens de grandeza maior.

## 6. Reprodução

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v

env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/benchmark.py --aquecimento 1 --repeticoes 5
```
