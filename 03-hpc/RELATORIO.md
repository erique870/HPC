# Relatório Técnico — Desafio 03: Inferência e Paralelização em CPU

## 1. Ambiente

- **SO / CPU:** `Linux-7.0.0-44-generic-x86_64` | `13th Gen Intel(R) Core(TM) i9-13900K` (32 núcleos lógicos; CPU híbrida com núcleos P e E, **sem fixação de núcleo**).
- **Software:** Python `3.12.16`, NumPy `2.2.6`, BLAS `scipy-openblas 0.3.29` (versões travadas em `uv.lock`).
- **Threads BLAS:** solicitadas `1` (`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, definidas antes de importar NumPy). Efetivas: `openblas` com `num_threads=1`, **observado no processo principal** (estratégias de 1 processo) e **em 2 processos filhos** (`spawn`). Os filhos foram observados em um *pool separado* com a mesma configuração, e não dentro do pool cronometrado.

## 2. Protocolo

- **Dados:** modelo fornecido (`64 → 32 → 1`, `float64`, ativação identidade); entradas sintéticas com semente `2027` (1.000, 10.000 e 100.000 linhas).
- **Correção:** em cada configuração, a saída foi comparada **linha a linha** com `saidas_esperadas.npy` (`rtol=1e-10`, `atol=1e-10`, forma `(n, 1)`, `float64`, finitude, ordem). Isso vale para as três estratégias nos três tamanhos, inclusive a escalar. A suíte tem 24 testes (uma observação, lote final incompleto, features incompatíveis).
- **Cronômetro (`time.perf_counter`):** modelo e arrays já em RAM; validação de correção **fora** do intervalo. Em `paralela_2p_spawn` o intervalo cobre o ciclo completo: criação do `Pool` (`spawn`), envio do modelo, envio dos lotes, cálculo, coleta e encerramento. Por configuração: **1 aquecimento e 5 repetições**.
- **Paralelo:** 2 processos, lote = `n / 4`, ou seja, `ceil(n / lote) = 4` tarefas. Pesos enviados uma vez por processo (`initializer`); cada lote de entradas vai por IPC (pickle) ao worker.

## 3. Resultados

Dados completos (tempos individuais, dispersão, threads) em `03-hpc/resultados/benchmark.csv` e `benchmark.json`. *Speedup* tem base em `vetorizada_1p` do mesmo `N`. O ganho da vetorização é a mediana da escalar dividida pela da vetorizada.

| Conjunto | N | Estratégia | Lote / tarefas | Mediana (ms) | Mín–Máx (ms) | Obs/s | Speedup | Ganho da vetorização |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `pequeno` | 1.000 | `referencia_escalar` | 1.000 / 1 | 192,281 | 187,882–199,641 | 5.201 | 0,001x | — |
| `pequeno` | 1.000 | `vetorizada_1p` | 1.000 / 1 | 0,147 | 0,144–0,208 | 6.780.810 | 1,000x | 1.304× |
| `pequeno` | 1.000 | `paralela_2p_spawn` | 250 / 4 | 52,781 | 52,377–53,570 | 18.946 | 0,003x | — |
| `medio` | 10.000 | `referencia_escalar` | 10.000 / 1 | 2.063,262 | 2.054,470–2.106,410 | 4.847 | 0,001x | — |
| `medio` | 10.000 | `vetorizada_1p` | 10.000 / 1 | 1,614 | 1,586–1,700 | 6.194.586 | 1,000x | 1.278× |
| `medio` | 10.000 | `paralela_2p_spawn` | 2.500 / 4 | 57,989 | 54,928–59,110 | 172.447 | 0,028x | — |
| `grande` | 100.000 | `referencia_escalar` | 100.000 / 1 | 20.378,162 | 20.373,716–20.760,626 | 4.907 | 0,001x | — |
| `grande` | 100.000 | `vetorizada_1p` | 100.000 / 1 | 18,359 | 16,461–18,648 | 5.446.833 | 1,000x | 1.110× |
| `grande` | 100.000 | `paralela_2p_spawn` | 25.000 / 4 | 106,033 | 102,084–116,382 | 943.100 | 0,173x | — |

## 4. Análise: medido vs. hipótese

**Medido**
1. **Vetorizar compensa muito:** a versão com BLAS é 1.110× a 1.304× mais rápida que os loops Python, nos três tamanhos. A escalar mantém ~4.800–5.200 obs/s em todos eles, ou seja, custo linear por linha.
2. **Dois processos ficaram mais lentos em todos os tamanhos** (speedup `0,003x`, `0,028x`, `0,173x`).
3. **Custo fixo do pool:** um `Pool` `spawn` vazio (2 processos, `initializer` do modelo, 4 tarefas sem cálculo) custou `52,87`, `52,63` e `52,30 ms` em `pequeno`, `medio` e `grande`, sem enviar dados. Esse custo é praticamente todo o tempo paralelo em `pequeno` (52,781 ms) e em `medio` (57,989 ms, só 5,4 ms acima do pool vazio).
4. **Serialização isolada:** `pickle` de ida e volta dos lotes, em um só processo, custou `0,03`, `0,35` e `4,66 ms`.
5. **Em `grande`** o ciclo paralelo (106,033 ms) fica 53,7 ms acima do pool vazio (52,30 ms). O `pickle` isolado explica ~4,7 ms disso.

**Hipótese (não medida)**
- Os ~49 ms restantes em `grande` devem vir de: transferência dos 51,2 MB pelo pipe do `Pool`, cálculo nos workers (idealmente ~9,2 ms cada, metade de 18,359 ms), remontagem do resultado e escalonamento. **Não isolei a transferência pelo pipe**, então não atribuo o salto à IPC.
- Como o custo fixo é ~52 ms, recriar o pool a cada inferência só tenderia a compensar se `vetorizada_1p` levasse bem mais que ~105 ms (o dobro do piso, antes de somar IPC). Isso é extrapolação: o maior tamanho medido leva 18,359 ms.

## 5. Recomendação e limitações

- **Recomendação:** usar **`vetorizada_1p`** nos três tamanhos medidos. A rede é pequena (2.113 parâmetros) e o cálculo cabe em poucos milissegundos.
- **Limitações:**
  1. Dados já em RAM: não mede leitura de disco nem *page cache* de `mmap`.
  2. O pool é recriado a cada chamada; pool reutilizado e memória compartilhada não foram avaliados (extensões opcionais).
  3. CPU híbrida sem fixação de núcleo: processos podem cair em núcleos P ou E. A dispersão é visível em `grande` paralelo (máx. 116,382 ms contra mediana 106,033 ms).
  4. Threads dos filhos observadas em pool separado, e não no pool cronometrado.
  5. Cinco repetições dão medianas estáveis aqui, mas não sustentam estatística de cauda. Entre duas execuções completas o piso do `Pool` variou de ~60 ms para ~52 ms, então esses valores absolutos dependem da carga da máquina no momento.

## 6. Reprodução

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v

env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/benchmark.py --conjuntos-referencia pequeno medio grande \
  --aquecimento 1 --repeticoes 5 --diagnostico-custos
```
