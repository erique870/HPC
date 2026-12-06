"""Funções reutilizáveis de inferência em CPU para o MLP linear."""

import numpy as np

from mlp import MLP, prever_oraculo, validar_entradas


def prever_vetorizado(modelo: MLP, entradas: np.ndarray) -> np.ndarray:
    """Executa inferência vetorizada das duas camadas afins em um único processo.

    Preserva dtype float64, forma (n, outputs) e a ordem das observações.
    """
    entradas_validadas = validar_entradas(modelo, entradas)
    if len(entradas_validadas) == 0:
        raise ValueError("As entradas devem conter ao menos uma observação.")
    return prever_oraculo(modelo, entradas_validadas)
