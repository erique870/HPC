"""Testes de correção para as estratégias de inferência em 03-hpc."""

import unittest

import numpy as np

from inferencia import contar_tarefas, prever_paralelo, prever_vetorizado
from mlp import ATOL, BASE, RTOL, carregar_modelo, prever_referencia


CONJUNTOS_E_LOTES = (
    ("pequeno", 250),
    ("medio", 2500),
    ("grande", 25000),
)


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
        for nome, _ in CONJUNTOS_E_LOTES:
            pasta = BASE / "dados" / nome
            entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
            esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
            with self.subTest(conjunto=nome, rows=len(entradas)):
                resultado = prever_vetorizado(self.modelo, entradas)
                self._verificar_saida(resultado, esperado)

    def test_referencia_escalar_no_conjunto_pequeno(self):
        pasta = BASE / "dados" / "pequeno"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
        resultado = prever_referencia(self.modelo, entradas)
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


class TestInferenciaParalela(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = carregar_modelo()

    def _verificar_saida(self, resultado: np.ndarray, esperado: np.ndarray) -> None:
        self.assertIsInstance(resultado, np.ndarray)
        self.assertEqual(resultado.dtype, np.float64)
        self.assertEqual(resultado.shape, esperado.shape)
        self.assertTrue(np.isfinite(resultado).all())
        np.testing.assert_allclose(resultado, esperado, rtol=RTOL, atol=ATOL)

    def test_conjuntos_benchmark_com_dois_processos(self):
        for nome, lote in CONJUNTOS_E_LOTES:
            pasta = BASE / "dados" / nome
            entradas = np.load(pasta / "entradas.npy", allow_pickle=False)
            esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)
            with self.subTest(conjunto=nome, rows=len(entradas), lote=lote):
                self.assertEqual(contar_tarefas(len(entradas), lote), 4)
                resultado = prever_paralelo(
                    self.modelo, entradas, processos=2, tamanho_lote=lote
                )
                self._verificar_saida(resultado, esperado)

    def test_uma_unica_observacao_paralela(self):
        pasta = BASE / "dados" / "exemplo"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)[:1]
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)[:1]
        resultado = prever_paralelo(self.modelo, entradas, processos=2, tamanho_lote=4)
        self.assertEqual(resultado.shape, (1, 1))
        self._verificar_saida(resultado, esperado)

    def test_lote_final_incompleto_e_preservacao_de_ordem(self):
        pasta = BASE / "dados" / "exemplo"
        entradas = np.load(pasta / "entradas.npy", allow_pickle=False)[:13]
        esperado = np.load(pasta / "saidas_esperadas.npy", allow_pickle=False)[:13]
        ordem = np.array([12, 3, 7, 0, 11, 2, 9, 5, 1, 8, 4, 10, 6])
        self.assertEqual(contar_tarefas(len(ordem), 5), 3)
        resultado = prever_paralelo(
            self.modelo, entradas[ordem], processos=2, tamanho_lote=5
        )
        self._verificar_saida(resultado, esperado[ordem])

    def test_rejeita_parametros_e_entradas_invalidas(self):
        entradas_validas = np.ones((4, self.modelo.features), dtype=np.float64)
        with self.assertRaises(ValueError):
            prever_paralelo(
                self.modelo,
                np.ones((4, self.modelo.features - 1), dtype=np.float64),
                processos=2,
                tamanho_lote=2,
            )
        with self.assertRaises(ValueError):
            prever_paralelo(
                self.modelo,
                np.empty((0, self.modelo.features), dtype=np.float64),
                processos=2,
                tamanho_lote=2,
            )
        with self.assertRaises(ValueError):
            prever_paralelo(self.modelo, entradas_validas, processos=0, tamanho_lote=2)
        with self.assertRaises(ValueError):
            prever_paralelo(self.modelo, entradas_validas, processos=2, tamanho_lote=0)
        with self.assertRaises(ValueError):
            contar_tarefas(0, 4)
        with self.assertRaises(ValueError):
            contar_tarefas(10, 0)


if __name__ == "__main__":
    unittest.main()
