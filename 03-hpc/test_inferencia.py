"""Testes de correção para as estratégias de inferência em 03-hpc."""

import unittest

import numpy as np

from inferencia import prever_vetorizado
from mlp import ATOL, BASE, RTOL, carregar_modelo


CONJUNTOS = ("pequeno", "medio", "grande")


class TestInferenciaVetorizada(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = carregar_modelo()

    def _verificar_saida(self, resultado: np.ndarray, esperado: np.ndarray) -> None:
        self.assertIsInstance(resultado, np.ndarray)
        self.assertEqual(resultado.dtype, np.float64)
        self.assertEqual(resultado.shape, esperado.shape)
        self.assertTrue(np.isfinite(resultado).all())
        np.testing.assert_allclose(resultado, esperado, rtol=RTOL, atol=ATOL)

    def test_conjuntos_benchmark_coincidem_com_saidas_esperadas(self):
        for nome in CONJUNTOS:
            pasta = BASE / "dados" / nome
            entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
            esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
            with self.subTest(conjunto=nome, rows=len(entradas)):
                resultado = prever_vetorizado(self.modelo, entradas)
                self._verificar_saida(resultado, esperado)

    def test_uma_unica_observacao(self):
        pasta = BASE / "dados" / "exemplo"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)[:1]
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)[:1]
        resultado = prever_vetorizado(self.modelo, entradas)
        self.assertEqual(resultado.shape, (1, 1))
        self._verificar_saida(resultado, esperado)

    def test_preserva_ordem_em_permutacao(self):
        pasta = BASE / "dados" / "exemplo"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)[:10]
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)[:10]
        ordem = np.array([9, 0, 4, 2, 7, 1, 8, 3, 6, 5])
        resultado = prever_vetorizado(self.modelo, entradas[ordem])
        self._verificar_saida(resultado, esperado[ordem])

    def test_rejeita_features_incompativeis_e_entrada_vazia(self):
        with self.assertRaises(ValueError):
            prever_vetorizado(self.modelo, np.ones((4, self.modelo.features - 1), dtype=np.float64))
        with self.assertRaises(ValueError):
            prever_vetorizado(self.modelo, np.empty((0, self.modelo.features), dtype=np.float64))


if __name__ == "__main__":
    unittest.main()
