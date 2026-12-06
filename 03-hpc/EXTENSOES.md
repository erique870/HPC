# Extensões Opcionais — Desafio 03 (HPC)

Este documento resume os experimentos opcionais especificados em `03-hpc/README.md`, executados separadamente da comparação principal (`03-hpc/RELATORIO.md`). Todos os registros brutos estão em `03-hpc/resultados/extensoes.csv` e `03-hpc/resultados/extensoes.json` (1 aquecimento, 5 repetições medidas com `time.perf_counter`, 1 thread BLAS por processo observada no pai e nos workers).

---

## 1. Pool reutilizado vs. ciclo completo e 2 vs. 4 processos (variação de lotes)

Para explicitar o custo de criação/inicialização/encerramento do `Pool` (`spawn`), cada configuração `(processos, lote)` foi medida nos dois cenários: **ciclo completo** e **pool reutilizado** (com processos já iniciados fora do cronômetro).

Destaques medidos (comparação completa em `extensoes.csv`):

| Conjunto | `vetorizada_1p` | Melhor `ciclo_completo_spawn` | Melhor `pool_reutilizado` | Speedup máx. do `pool_reutilizado` |
| --- | ---: | --- | --- | ---: |
| `pequeno` (`1.000`) | `0,157 ms` | `65,220 ms` (2p, lote 63, 16 tarefas) | `0,261 ms` (2p, lote 250, 4 tarefas) | `0,603x` |
| `medio` (`10.000`) | `1,799 ms` | `70,757 ms` (2p, lote 1.250, 8 tarefas) | `2,606 ms` (4p, lote 1.250, 8 tarefas) | `0,690x` |
| `grande` (`100.000`) | `19,908 ms` | `108,431 ms` (4p, lote 12.500, 8 tarefas) | `46,917 ms` (2p, lote 12.500, 8 tarefas) | `0,424x` |

**Conclusão observada:**
- Reutilizar o pool elimina o piso fixo de ~65–70 ms de `spawn`, derrubando a latência em até `260×` no `pequeno` (`68,107 ms → 0,261 ms`) e `2,4×` no `grande` (`113,451 ms → 46,917 ms`).
- Ainda assim, **nenhuma configuração paralela superou `vetorizada_1p`**, mesmo com pool aquecido e 4 processos: em `100.000` linhas (`51,2 MB`), apenas serializar/transferir os lotes via IPC + remontar o resultado já custa mais (`46,917 ms`) do que calcular as duas camadas em um único processo (`19,908 ms`).
- Granularidade muito fina (`16` tarefas em `pequeno` com 4p: `1,053 ms`; em `grande` com 4p: `63,653 ms`) piora a latência por excesso de mensagens IPC.

---

## 2. Memória RSS (pai + filhos) com `psutil`

Medição no conjunto `grande` (`100.000` linhas), intervalo de amostragem de `0,005 s` (`5 ms`) após `1` execução prévia de aquecimento em todos os cenários:

| Cenário (`grande`) | Baseline RSS | Pico observado | Delta | Amostras |
| --- | ---: | ---: | ---: | ---: |
| `vetorizada_1p` | `190,3 MB` | `224,0 MB` | `33,7 MB` | 6 |
| `ciclo_completo_2p_lote_25000` | `215,2 MB` | `352,4 MB` | `137,2 MB` | 24 |
| `ciclo_completo_4p_lote_12500` | `228,1 MB` | `453,5 MB` | `225,4 MB` | 21 |
| `pool_reutilizado_2p_lote_25000` | `321,3 MB` | `357,5 MB` | `36,2 MB` | 14 |

**Ressalvas obrigatórias:**
- Ao somar RSS de pai e filhos, páginas compartilhadas (bibliotecas/código) podem ser contadas mais de uma vez.
- Picos curtos abaixo de `5 ms` podem escapar (notadamente em `vetorizada_1p`, que dura ~20 ms e teve 6 amostras).
- Alocadores retêm memória entre chamadas (por isso o baseline de `pool_reutilizado_2p` já começa em `321,3 MB`, com os 2 workers vivos).
- Os totais observados não representam memória exclusiva do cálculo.

---

## 3. Fusão algébrica das duas camadas (`y = Xw + b`)

Avaliada separadamente (reduz trabalho aritmético, não mede paralelismo):

- **Custo de preparar `w = W1 @ W2` e `b = b1 @ W2 + b2`:** mediana de **`0,0037 ms`** (`min=0,0031 ms`, `max=0,0099 ms`).

| Conjunto | 2 camadas (`prever_vetorizado`) | Fundida (`y = Xw + b`) | Ganho da fusão | Economia/inferência | Inferências p/ amortizar |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pequeno` (`1.000`) | `0,239 ms` | `0,027 ms` | `8,80x` | `0,212 ms` | `1` |
| `medio` (`10.000`) | `1,077 ms` | `0,182 ms` | `5,91x` | `0,895 ms` | `1` |
| `grande` (`100.000`) | `19,180 ms` | `5,054 ms` | `3,80x` | `14,126 ms` | `1` |

Como o preparo leva apenas `~3,7 µs`, ele é **amortizado já na primeira inferência** em todos os três tamanhos.

![Memória RSS e Fusão Algébrica](resultados/fig_extensoes.png)

*(Nota: a soma RSS de pai e filhos pode contar páginas compartilhadas mais de uma vez; ver ressalvas na Seção 2.)*

---

## 4. Reprodução

```bash
env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python -m unittest discover -s 03-hpc -p 'test_*.py' -v

env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --frozen python 03-hpc/extensoes.py --aquecimento 1 --repeticoes 5
```
