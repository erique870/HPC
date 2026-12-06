"""Testes de correção e integração para as extensões opcionais em 03-hpc."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extensoes import executar_extensoes
from inferencia import (
    criar_pool_inferencia,
    preparar_parametros_afins,
    prever_afim_vetorizado,
    prever_paralelo,
    prever_paralelo_em_pool,
)
from mlp import ATOL, BASE, RTOL, carregar_modelo


class TestExtensoes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = carregar_modelo()

    def _verificar_saida(self, resultado: np.ndarray, esperado: np.ndarray) -> None:
        self.assertEqual(resultado.dtype, np.float64)
        self.assertEqual(resultado.shape, esperado.shape)
        self.assertTrue(np.isfinite(resultado).all())
        np.testing.assert_allclose(resultado, esperado, rtol=RTOL, atol=ATOL)

    def test_pool_reutilizado_com_4_processos_e_lote_incompleto(self):
        pasta = BASE / "dados" / "exemplo"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)[:17]
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)[:17]
        with criar_pool_inferencia(self.modelo, processos=4) as pool:
            saida1 = prever_paralelo_em_pool(pool, self.modelo, entradas, tamanho_lote=5)
            saida2 = prever_paralelo_em_pool(pool, self.modelo, entradas[:1], tamanho_lote=5)
        self._verificar_saida(saida1, esperado)
        self._verificar_saida(saida2, esperado[:1])

        saida_4p = prever_paralelo(self.modelo, entradas, processos=4, tamanho_lote=5)
        self._verificar_saida(saida_4p, esperado)

    def test_fusao_afim_coincide_nos_tres_conjuntos(self):
        w_efetivo, b_efetivo = preparar_parametros_afins(self.modelo)
        for nome in ("pequeno", "medio", "grande"):
            pasta = BASE / "dados" / nome
            entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
            esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
            with self.subTest(conjunto=nome):
                saida = prever_afim_vetorizado(
                    self.modelo, entradas, w_efetivo=w_efetivo, b_efetivo=b_efetivo
                )
                self._verificar_saida(saida, esperado)

    def test_executar_extensoes_gera_csv_e_json_completos(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            csv_path = pasta / "ext.csv"
            json_path = pasta / "ext.json"
            payload = executar_extensoes(
                conjuntos=["pequeno"],
                processos_lista=[2],
                divisores_lote=[4],
                aquecimento=1,
                repeticoes=1,
                conjunto_memoria="pequeno",
                intervalo_rss_s=0.005,
                saida_csv=csv_path,
                saida_json=json_path,
            )
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                linhas = list(csv.DictReader(f))
            # 1 vetorizada_1p + 1 ciclo_completo + 1 pool_reutilizado
            self.assertEqual(len(linhas), 3)
            self.assertIn("ressalvas_memoria", payload["protocolo"])
            self.assertEqual(len(payload["memoria_rss"]), 4)
            for m in payload["memoria_rss"]:
                self.assertGreater(m["n_amostras"], 0)
                self.assertGreater(m["pico_rss_bytes"], 0)
            self.assertEqual(len(payload["fusao_afim"]["comparacoes"]), 1)
            dados_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("fusao_afim", dados_json)


if __name__ == "__main__":
    unittest.main()
