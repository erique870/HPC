"""Gera gráficos PNG reproduzíveis a partir dos JSONs de benchmark e extensões."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlp import BASE


RESULTADOS_PADRAO = BASE / "resultados"


def configurar_estilo() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def gerar_fig_latencia(bench: dict, destino: Path) -> None:
    conjuntos = ["pequeno", "medio", "grande"]
    labels = ["1.000 linhas\n(0,51 MB)", "10.000 linhas\n(5,12 MB)", "100.000 linhas\n(51,2 MB)"]
    by_key = {(r["conjunto"], r["estrategia"]): r["latencia_ms"] for r in bench["resultados"]}

    esc = [by_key[(c, "referencia_escalar")] for c in conjuntos]
    par = [by_key[(c, "paralela_2p_spawn")] for c in conjuntos]
    vet = [by_key[(c, "vetorizada_1p")] for c in conjuntos]

    x = np.arange(len(conjuntos))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    b1 = ax.bar(x - w, esc, w, label="Escalar (Python)", color="#C0392B")
    b2 = ax.bar(x, par, w, label="Paralela 2p (spawn)", color="#D68910")
    b3 = ax.bar(x + w, vet, w, label="Vetorizada 1p (BLAS)", color="#1B4F72")

    ax.set_yscale("log")
    ax.set_title("Latência mediana por estratégia (escala logarítmica)", pad=10, fontweight="bold")
    ax.set_ylabel("Mediana da latência (ms, escala log)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.08, 70000)
    ax.legend(frameon=False, loc="upper left")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.2f}" if h < 1 else (f"{h:.1f}" if h < 1000 else f"{h/1000:.1f}s")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)


def gerar_fig_custos(bench: dict, ext: dict | None, destino: Path) -> None:
    by_key = {(r["conjunto"], r["estrategia"]): r["latencia_ms"] for r in bench["resultados"]}
    vet_g = by_key[("grande", "vetorizada_1p")]
    par_g = by_key[("grande", "paralela_2p_spawn")]
    diag_g = bench["diagnostico_custos"]["grande"]["componentes"]
    pool_vazio_g = diag_g["pool_vazio"]["mediana_s"] * 1000.0
    pickle_g = diag_g["pickle_ida_volta"]["mediana_s"] * 1000.0

    categorias = ["Vetorizada 1p\n(base)", "pickle isolado\n(51,2 MB)"]
    valores = [vet_g, pickle_g]
    cores = ["#1B4F72", "#5D6D7E"]

    if ext is not None:
        reuso_g = min(
            r["latencia_ms"]
            for r in ext["paralelismo_e_lotes"]
            if r["conjunto"] == "grande" and r["modo"] == "pool_reutilizado"
        )
        categorias.append("Pool reutilizado\n(melhor: 2p, 8 tarefas)")
        valores.append(reuso_g)
        cores.append("#2E86C1")

    categorias.extend(["Pool spawn vazio\n(2p, sem dados)", "Paralela 2p spawn\n(ciclo completo)"])
    valores.extend([pool_vazio_g, par_g])
    cores.extend(["#D68910", "#C0392B"])

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    y = np.arange(len(categorias))
    bars = ax.barh(y, valores, color=cores, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(categorias)
    ax.set_title("Decomposição de custos medidos em N = 100.000 (51,2 MB)", pad=10, fontweight="bold")
    ax.set_xlabel("Mediana de tempo (ms)")
    ax.set_xlim(0, max(valores) * 1.18)

    for bar, val in zip(bars, valores):
        ax.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} ms",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)


def gerar_fig_extensoes(ext: dict, destino: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Painel A: Memória RSS (pai + filhos)
    mem = ext["memoria_rss"]
    nomes_curtos = ["1p\nvetorizada", "2p\nciclo comp.", "4p\nciclo comp.", "2p\npool reuso"]
    bases = [m["baseline_rss_mb"] for m in mem]
    picos = [m["pico_rss_mb"] for m in mem]

    x1 = np.arange(len(mem))
    w = 0.35
    b_base = ax1.bar(x1 - w / 2, bases, w, label="Baseline RSS", color="#85929E")
    b_pico = ax1.bar(x1 + w / 2, picos, w, label="Pico RSS observado", color="#1B4F72")
    ax1.set_title("Memória RSS (pai + filhos, N = 100k)", pad=10, fontweight="bold")
    ax1.set_ylabel("RSS somado (MB)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(nomes_curtos)
    ax1.set_ylim(0, max(picos) * 1.18)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)
    for bar in b_pico:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 6,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Painel B: Fusão algébrica y = Xw + b
    comp = ext["fusao_afim"]["comparacoes"]
    labels2 = ["1k", "10k", "100k"]
    t_2c = [c["mediana_2_camadas_ms"] for c in comp]
    t_afim = [c["mediana_afim_ms"] for c in comp]
    ganhos = [c["speedup_fusao_sobre_2_camadas"] for c in comp]

    x2 = np.arange(len(comp))
    ax2.bar(x2 - w / 2, t_2c, w, label="2 camadas (BLAS)", color="#D68910")
    b_afim = ax2.bar(x2 + w / 2, t_afim, w, label="Fundida y = Xw + b", color="#1E8449")
    ax2.set_yscale("log")
    ax2.set_title("Fusão algébrica y = Xw + b (amortizada em 1 inf.)", pad=10, fontweight="bold")
    ax2.set_ylabel("Mediana da latência (ms, escala log)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2)
    ax2.set_ylim(0.015, max(t_2c) * 3.0)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
    for bar, g in zip(b_afim, ganhos):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.25,
            f"{g:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1E8449",
        )

    fig.tight_layout()
    fig.savefig(destino, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-json", type=Path, default=RESULTADOS_PADRAO / "benchmark.json")
    parser.add_argument("--extensoes-json", type=Path, default=RESULTADOS_PADRAO / "extensoes.json")
    parser.add_argument("--saida-dir", type=Path, default=RESULTADOS_PADRAO)
    args = parser.parse_args()

    configurar_estilo()
    args.saida_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads(args.benchmark_json.read_text(encoding="utf-8"))
    ext = (
        json.loads(args.extensoes_json.read_text(encoding="utf-8"))
        if args.extensoes_json.exists()
        else None
    )

    f_lat = args.saida_dir / "fig_latencia.png"
    f_custos = args.saida_dir / "fig_custos.png"
    gerar_fig_latencia(bench, f_lat)
    gerar_fig_custos(bench, ext, f_custos)
    print(f"Gerado: {f_lat}")
    print(f"Gerado: {f_custos}")

    if ext is not None:
        f_ext = args.saida_dir / "fig_extensoes.png"
        gerar_fig_extensoes(ext, f_ext)
        print(f"Gerado: {f_ext}")


if __name__ == "__main__":
    main()
