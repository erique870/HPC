"""Testes unitários e de integração para 03-hpc/benchmark.py."""

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

from benchmark import (
    aplicar_speedup,
    escolher_tamanho_lote,
    executar_benchmark,
    formatar_threads_efetivas,
    resumir_medicao,
)
from inferencia import observar_threads_workers


class TestBenchmark(unittest.TestCase):
    def test_escolher_tamanho_lote(self):
        self.assertEqual(escolher_tamanho_lote(1000, 200, 2), 200)
        self.assertEqual(escolher_tamanho_lote(1000, None, 2), 250)
        self.assertEqual(escolher_tamanho_lote(3, None, 2), 1)

    def test_resumir_medicao_e_aplicar_speedup(self):
        base = resumir_medicao(
            conjunto="pequeno",
            tamanho=1000,
            estrategia="vetorizada_1p",
            processos=1,
            lote=1000,
            tarefas=1,
            tempos=[0.004, 0.002, 0.003, 0.005, 0.003],
            threads_solicitadas='{"OPENBLAS_NUM_THREADS": "1"}',
            threads_efetivas="não observável",
        )
        paralelo = resumir_medicao(
            conjunto="pequeno",
            tamanho=1000,
            estrategia="paralela_2p_spawn",
            processos=2,
            lote=250,
            tarefas=4,
            tempos=[0.010, 0.006, 0.006, 0.008, 0.006],
            threads_solicitadas='{"OPENBLAS_NUM_THREADS": "1"}',
            threads_efetivas="não observável",
        )
        self.assertAlmostEqual(base["mediana_s"], 0.003)
        self.assertAlmostEqual(base["minimo_s"], 0.002)
        self.assertAlmostEqual(base["maximo_s"], 0.005)
        self.assertAlmostEqual(base["dispersao_s"], 0.003)
        self.assertAlmostEqual(base["latencia_ms"], 3.0)
        self.assertAlmostEqual(base["throughput_obs_s"], 1000 / 0.003)

        aplicar_speedup([base, paralelo])
        self.assertAlmostEqual(base["speedup"], 1.0)
        self.assertAlmostEqual(paralelo["speedup"], 0.5)
        self.assertEqual(paralelo["speedup_base"], "vetorizada_1p")

    def test_threads_efetivas_dos_workers_sao_observadas_nos_filhos(self):
        obs = observar_threads_workers(2)
        self.assertGreaterEqual(obs["pids_observados"], 1)
        self.assertEqual(len(obs["processos"]), obs["pids_observados"])
        for pid, info in obs["processos"].items():
            self.assertNotEqual(pid, os.getpid())
            self.assertTrue(info == "não observável" or isinstance(info, list))
        self.assertEqual(formatar_threads_efetivas("não observável"), "não observável")

    def test_origem_das_threads_efetivas_difere_entre_serial_e_paralelo(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            ambiente, registros = executar_benchmark(
                conjuntos=["pequeno"],
                conjuntos_referencia=[],
                aquecimento=0,
                repeticoes=1,
                processos=2,
                tamanho_lote=250,
                saida_csv=pasta / "b.csv",
                saida_json=pasta / "b.json",
            )
        self.assertIn("threads_efetivas_workers", ambiente)
        por_estrategia = {r["estrategia"]: r["threads_efetivas"] for r in registros}
        self.assertTrue(por_estrategia["vetorizada_1p"].startswith("observado no processo principal"))
        self.assertTrue(por_estrategia["paralela_2p_spawn"].startswith("observado em processos filhos"))

    def test_diagnostico_custos_gera_secao_no_json_e_e_opcional(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            for ativo in (False, True):
                destino = pasta / f"b_{ativo}.json"
                executar_benchmark(
                    conjuntos=["pequeno"],
                    conjuntos_referencia=[],
                    aquecimento=0,
                    repeticoes=2,
                    processos=2,
                    tamanho_lote=250,
                    saida_csv=pasta / f"b_{ativo}.csv",
                    saida_json=destino,
                    diagnostico_custos=ativo,
                )
                dados = json.loads(destino.read_text(encoding="utf-8"))
                if not ativo:
                    self.assertNotIn("diagnostico_custos", dados)
                    continue
                diag = dados["diagnostico_custos"]["pequeno"]
                self.assertEqual(diag["tarefas"], 4)
                self.assertEqual(diag["bytes_entrada"], 1000 * 64 * 8)
                for nome in ("pool_vazio", "pickle_ida_volta"):
                    comp = diag["componentes"][nome]
                    self.assertEqual(len(comp["tempos_individuais_s"]), 2)
                    self.assertGreater(comp["mediana_s"], 0)
                # O pool vazio (spawn) custa bem mais que serializar 0,5 MB.
                self.assertGreater(
                    diag["componentes"]["pool_vazio"]["mediana_s"],
                    diag["componentes"]["pickle_ida_volta"]["mediana_s"],
                )

    def test_executar_benchmark_gera_csv_e_json_validos(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            csv_path = pasta / "bench.csv"
            json_path = pasta / "bench.json"
            ambiente, registros = executar_benchmark(
                conjuntos=["pequeno"],
                conjuntos_referencia=[],
                aquecimento=1,
                repeticoes=2,
                processos=2,
                tamanho_lote=250,
                saida_csv=csv_path,
                saida_json=json_path,
            )
            self.assertIn("os", ambiente)
            self.assertIn("cpu", ambiente)
            self.assertEqual(len(registros), 2)
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            with csv_path.open("r", encoding="utf-8", newline="") as f:
                linhas = list(csv.DictReader(f))
            self.assertEqual(len(linhas), 2)
            for coluna in (
                "tamanho",
                "estrategia",
                "processos",
                "threads_solicitadas",
                "lote",
                "tarefas",
                "tempos_individuais_s",
                "mediana_s",
                "dispersao_s",
                "throughput_obs_s",
                "speedup",
                "speedup_base",
            ):
                self.assertIn(coluna, linhas[0])

            dados_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("ambiente", dados_json)
            self.assertIn("protocolo", dados_json)
            self.assertEqual(len(dados_json["resultados"]), 2)


if __name__ == "__main__":
    unittest.main()
