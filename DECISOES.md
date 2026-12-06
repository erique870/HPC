# Registro de Decisões e Justificativas — Desafio 03 (HPC)

Este documento registra as decisões técnicas e operacionais tomadas ao longo do desenvolvimento do **Desafio 03 — Inferência e paralelização em CPU**, com suas respectivas justificativas e referências.

---

## 1. Escolha do desafio e manutenção do modelo fornecido

- **Decisão:** Seguir com o **Desafio 03 (HPC — Inferência e paralelização em CPU)** utilizando o modelo pré-construído em `03-hpc/modelo/modelo.npz` (arquitetura `64 → 32 → 1`, `float64`, ativação identidade, semente `2026`).
- **Justificativa:**
  - O processo seletivo pede a entrega de exatamente **uma** das três trilhas (`Antigravity/internship-hpc-mlops-ai-research-challenge.md`).
  - O repositório já contém o kit do Desafio 03 e o parecer de aderência registrado em `Antigravity/SKILL.md`.
  - O enunciado (`03-hpc/README.md`) determina que não há treinamento e que a comparação principal deve manter a arquitetura padrão fornecida (alterações de arquitetura são apenas extensões opcionais).

---

## 2. Sincronização do ambiente com `uv` e `uv.lock`

- **Decisão:** Embora a validação inicial tenha sido feita com o `python3` do sistema (`3.14.4`, `numpy 2.3.5`) por ausência temporária do binário `uv`, após a instalação do `uv` (`0.13.13`) o ambiente foi sincronizado via `uv sync --frozen` (criando `.venv` com **CPython 3.12.16** e as 24 dependências travadas em `uv.lock`, incluindo `numpy==2.2.6` e `psutil==7.0.0`).
- **Justificativa:**
  - `pyproject.toml` e `03-hpc/README.md` fixam Python `3.12` (`>=3.12,<3.13`) e versões exatas no `uv.lock`.
  - Pacotes exigidos ou úteis para o benchmark e análise (`psutil`, `pandas`, `matplotlib`) não estavam disponíveis no Python global do sistema.
  - Executar com o ambiente travado garante reprodutibilidade numérica e consistência com o ambiente de avaliação.

---

## 3. Geração dos conjuntos de benchmark no ambiente travado

- **Decisão:** Gerar os três conjuntos obrigatórios com `--seed 2027` usando `uv run --frozen python 03-hpc/gerar_entradas.py`, substituindo os arquivos gerados anteriormente fora do `.venv`:
  - `03-hpc/dados/pequeno` (`1.000` linhas)
  - `03-hpc/dados/medio` (`10.000` linhas)
  - `03-hpc/dados/grande` (`100.000` linhas)
- **Justificativa:**
  - Garante que os arquivos `.npy` e `metadados.json` sejam produzidos exatamente sob `Python 3.12.16` e `numpy==2.2.6`.
  - Mantém a mesma semente (`2027`) e os mesmos dados para todas as estratégias comparadas, conforme exigido em `03-hpc/README.md`.

---

## 4. Preservação integral dos arquivos do kit base

- **Decisão:** Não modificar `03-hpc/mlp.py`, `03-hpc/exemplo.py`, `03-hpc/gerar_modelo.py`, `03-hpc/gerar_entradas.py` ou `03-hpc/test_hpc.py`; implementar toda a solução (inferência, testes próprios, benchmark e relatório) em arquivos novos.
- **Justificativa:**
  - Requisito explícito de `03-hpc/README.md` ("Crie sua solução em arquivos próprios, preservando o material fornecido").
  - Preserva os hashes SHA-256 registrados em `MANIFESTO.json` e mantém os testes originais do kit como linha de base intacta.

---

## 5. Separação entre diagnóstico (`AGY.md`) e histórico de decisões (`DECISOES.md`)

- **Decisão:** Manter o panorama inicial do repositório em `AGY.md` e registrar cada decisão tomada e sua justificativa em `DECISOES.md`.
- **Justificativa:**
  - Facilita a rastreabilidade das escolhas metodológicas ao longo da implementação, reduz o retrabalho ao redigir o relatório final (limite de 2 páginas) e organiza argumentos objetivos para a entrevista técnica.

---

## 6. Desenho da inferência vetorizada e paralela (`03-hpc/inferencia.py`)

- **Decisão:**
  - **Vetorizada (`prever_vetorizado`):** valida entrada não vazia, tipo `float64` e número de features via `mlp.validar_entradas`, reutilizando `mlp.prever_oraculo` para as duas camadas afins.
  - **Paralela (`prever_paralelo`):** utiliza `multiprocessing.get_context("spawn")` com `processos=2` por padrão, *worker* no nível do módulo (`_inicializar_worker` e `_executar_lote`), particionamento em lotes de tamanho configurável (`contar_tarefas` = `ceil(n / tamanho_lote)`) e recomposição ordenada das saídas em um array pré-alocado `float64`.
- **Transferência e compartilhamento de dados:**
  - **Pesos (`modelo`):** enviados uma única vez por processo filho na inicialização do `Pool` via `initializer=_inicializar_worker, initargs=(modelo,)` (2.113 parâmetros `float64`, ~17 KB).
  - **Entradas e saídas:** cada tarefa envia uma fatia `(inicio, np.asarray(entradas[inicio:fim]))` por IPC (*pickle* via *pipe* do `Pool`) e retorna `(inicio, bloco_saida)`, permitindo recompor `saidas[inicio:inicio + len(bloco)] = bloco` na ordem exata, sem depender de `mmap` compartilhado entre processos filhos e mantendo o custo de comunicação explícito e mensurável na comparação do ciclo completo.
- **Justificativa:**
  - Atende integralmente ao protocolo de `03-hpc/README.md` (`spawn`, funções no nível do módulo, preservação da ordem e forma `(n, 1)`).
  - Evita reenviar o modelo a cada lote e isola o custo real de criação/inicialização/IPC/encerramento do `Pool`.

---

## 7. Controle de threads BLAS nativas e cobertura de testes (`03-hpc/test_inferencia.py`)

- **Decisão:**
  - Solicitar **1 thread BLAS por processo** via variáveis de ambiente (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) antes de iniciar o Python/importar NumPy, para que os processos filhos criados por `spawn` herdem essas variáveis antes de importar NumPy.
  - Validar `prever_vetorizado` e `prever_paralelo` integralmente nos três conjuntos (`pequeno`, `medio`, `grande`) contra `saidas_esperadas.npy` (`rtol=1e-10`, `atol=1e-10`), `prever_referencia` no conjunto `pequeno`, além de `n=1`, lote final incompleto (`13` linhas em lotes de `5`), permutação de ordem e rejeição de entradas/parâmetros inválidos.
- **Justificativa:**
  - Impede *oversubscription* (múltiplos processos disputando núcleos com múltiplas threads BLAS cada) durante execuções paralelas e benchmarks.
  - Cobre todos os critérios de correção e casos de borda exigidos antes de iniciar as medições de desempenho.

---

## 8. Protocolo do benchmark e escopo da referência escalar (`03-hpc/benchmark.py`)

- **Decisão:**
  - **Fronteira do cronômetro (`time.perf_counter`):** carregar `modelo` e arrays em RAM e validar `rtol=1e-10`/`atol=1e-10` **fora** do intervalo medido; na estratégia paralela (`paralela_2p_spawn`), cronometrar o ciclo completo (`Pool(spawn)` → inicialização → envio por IPC → cálculo → coleta → encerramento).
  - **Particionamento padrão:** quando `--tamanho-lote` não é informado, dividir em `max(4, 2 * processos)` tarefas (`4` tarefas para `2` processos: lotes `250`, `2.500` e `25.000` para `pequeno`, `medio` e `grande`).
  - **Referência escalar (`prever_referencia`):** executada por padrão apenas no conjunto `pequeno` (`--conjuntos-referencia pequeno`), omitindo `medio` e `grande` sem extrapolar valores.
  - **Observabilidade BLAS:** configurar variáveis de ambiente no topo do script (antes de `import numpy`) e registrar threads efetivas via `threadpoolctl` (`openblas`, `num_threads=1`).
- **Justificativa:**
  - Segue o protocolo de medição exigido por `03-hpc/README.md`, garantindo comparação justa em RAM entre `vetorizada_1p` e `paralela_2p_spawn` e evidenciando o custo real de `spawn` + IPC.
  - Evita tempo proibitivo da referência escalar em 10k/100k linhas mantendo transparência total do que foi efetivamente medido.

---

## 9. Refinamentos da revisão do benchmark (`fix/hpc-revisao-benchmark`)

- **Decisão:**
  - **Validação única (`_calcular_sem_validacao` em `03-hpc/inferencia.py`):** centralizar `validar_entradas` uma única vez na entrada pública (`prever_vetorizado` e `prever_paralelo`), removendo a revalidação redundante dentro de `_executar_lote`.
  - **Threads BLAS observadas nos filhos (`observar_threads_workers`):** coletar `threadpool_info()` dentro de processos filhos criados com `spawn` em um pool separado (mesma configuração), distinguindo explicitamente no CSV/JSON o que foi observado no processo principal vs. nos workers.
  - **Diagnóstico opcional de custos (`--diagnostico-custos` em `03-hpc/benchmark.py`):** medir separadamente `pool_vazio` (criação/inicialização/encerramento do `Pool` com `_tarefa_vazia`) e `pickle_ida_volta` dos lotes, gravando em `diagnostico_custos` no JSON.
  - **Referência escalar nos três conjuntos:** executar o benchmark oficial com `--conjuntos-referencia pequeno medio grande --diagnostico-custos`, removendo a justificativa de "custo proibitivo" (~2 min em `grande` para 1 aquecimento + 5 repetições) e reportando o ganho explícito da vetorização (`1.110×–1.304×`).
  - **Documentação da solução em `03-hpc/SOLUCAO.md`:** documentar comandos, mapa de arquivos e todos os parâmetros da CLI sem alterar `README.md` da raiz ou `03-hpc/README.md` (ambos listados em `MANIFESTO.json`).
  - **Limitações adicionais no relatório (`03-hpc/RELATORIO.md`):** registrar explicitamente a arquitetura híbrida da CPU (`i9-13900K`, núcleos P e E sem `taskset`), a observação dos workers em pool separado e a variação entre execuções do piso do `Pool` (`~60 ms` vs. `~52 ms`).
- **Justificativa:**
  - Garante tratamento simétrico entre estratégias vetorizada e paralela.
  - Transforma o piso fixo do `spawn` (~52 ms) e o custo de `pickle` (~4,7 ms em 100k) em evidências medidas, separando-os claramente das parcelas ainda não isoladas (pipe IPC, cálculo nos workers e remontagem).
  - Preserva 100% dos hashes SHA-256 do kit em `MANIFESTO.json` enquanto oferece instruções reproduzíveis completas.

---

## 10. Adequação do `README.md` raiz e `03-hpc/SOLUCAO.md` às Global Guidelines

- **Decisão:**
  - Expandir o `README.md` da raiz para atender integralmente ao checklist de `global-guidelines.md` (*Overview*, *Architecture*, *How to Run*, *Demo Guide*), alterando intencionalmente apenas o hash de `README.md` em relação ao `MANIFESTO.json` original do kit.
  - Adicionar diagrama de arquitetura e seção explícita de *Demo Guide* em `03-hpc/SOLUCAO.md`.
  - Mover `AGY.md` e `global-guidelines.md` para `Antigravity/` (ignorado no `.gitignore`) para manter a raiz limpa e coerente com o estado entregue.
- **Justificativa:**
  - `README.md` é a porta de entrada principal para qualquer avaliador seguindo as *Global Guidelines*; mantê-lo apenas com o texto inicial do kit omitiria arquitetura, relatório e guia de demonstração.
  - Todos os demais 18 arquivos técnicos e de dados registrados em `MANIFESTO.json` (incluindo `03-hpc/README.md`, `mlp.py`, `modelo/`, `dados/exemplo/`, geradores e `test_hpc.py`) permanecem 100% intactos.

---

## 11. Implementação das extensões opcionais em módulo separado (`feat/hpc-extensoes`)

- **Decisão:**
  - Adicionar `criar_pool_inferencia`, `prever_paralelo_em_pool`, `preparar_parametros_afins` e `prever_afim_vetorizado` em `03-hpc/inferencia.py` (extraindo o helper compartilhado `_executar_em_pool`).
  - Implementar os 4 experimentos opcionais em `03-hpc/extensoes.py` (com testes em `03-hpc/test_extensoes.py`, saídas em `03-hpc/resultados/extensoes.{csv,json}` e síntese em `03-hpc/EXTENSOES.md`), sem alterar `03-hpc/benchmark.py` nem `03-hpc/RELATORIO.md`.
- **Justificativa:**
  - Cumpre a diretriz de `03-hpc/README.md` de manter a fusão algébrica separada e não substituir a comparação principal das duas camadas (além de preservar `RELATORIO.md` dentro do limite de 2 páginas).
  - Comprova experimentalmente que mesmo reutilizando o `Pool` (eliminando os ~52–60 ms de `spawn`), a versão paralela continua atrás da `vetorizada_1p` (`0,424x` em 100k linhas) devido ao custo de IPC/serialização frente a um cálculo de apenas `~19,9 ms`, e quantifica o custo de memória RSS (`psutil`) e o ganho da fusão `y = Xw + b` (`3,80x–8,80x`, amortizado em 1 inferência).





