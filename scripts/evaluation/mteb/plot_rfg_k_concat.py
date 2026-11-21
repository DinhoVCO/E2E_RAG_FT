#!/usr/bin/env python3
"""Plot the RFG concat k ablation relative to conventional retrieval (validation split).

The values are read from the k-selection report instead of being hard-coded:
  - reports/k_selection_dev/k_grid.csv              (RFG nDCG@10 per k, dev/test)
  - reports/k_selection_dev/baseline_sin_expansion.csv (retrieval without expansion)

Both files are produced by scripts/analysis/k_selection_dev.py and
scripts/analysis/rfg_baseline_dev.py. The selected value (k=7) is the one
adopted in Chapter 5, chosen on the validation split.

Usage:
    uv run python scripts/evaluation/mteb/plot_rfg_k_concat.py [--split dev|test]
Output:
    reports/rfg_k_<split>/rfg_k_delta_ndcg10.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "k_selection_dev"

K_VALUES = np.array([1, 3, 5, 7, 10])
SELECTED_K = 7
DATASETS = {
    "bioasq-resplit": "BioASQ-resplit",
    "narrativeqa": "NarrativeQA",
    "qasper": "QASPER",
    "telco-dpr": "Telco-DPR",
}


def load_deltas(split: str) -> tuple[dict[str, list[float]], list[float]]:
    """Return nDCG@10 deltas (x100) per dataset and their macro average."""
    with (REPORT_DIR / "baseline_sin_expansion.csv").open() as fh:
        baseline = {row["dataset"]: float(row[f"ndcg10_{split}"]) for row in csv.DictReader(fh)}
    grid: dict[tuple[str, int], float] = {}
    with (REPORT_DIR / "k_grid.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["metodo"] == "RFG":
                grid[(row["dataset"], int(row["k"]))] = float(row[f"ndcg10_{split}"])
    deltas = {
        label: [grid[(ds, int(k))] - baseline[ds] for k in K_VALUES]
        for ds, label in DATASETS.items()
    }
    macro = [float(np.mean([values[i] for values in deltas.values()])) for i in range(len(K_VALUES))]
    return deltas, macro


def main() -> None:
    """Generate publication-ready PNG and PDF versions of the ablation plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()

    deltas, macro_average = load_deltas(args.split)
    for label, values in deltas.items():
        print(label, [round(v, 2) for v in values])
    print("Média macro", [round(v, 2) for v in macro_average])

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(8.6, 5.2))

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    markers = ["o", "s", "^", "D"]
    for (dataset, values), color, marker in zip(deltas.items(), colors, markers, strict=True):
        axis.plot(K_VALUES, values, color=color, marker=marker, linewidth=1.7, markersize=5.5, label=dataset)

    axis.plot(
        K_VALUES,
        macro_average,
        color="#222222",
        marker="o",
        linewidth=2.8,
        markersize=6,
        label="Média macro",
        zorder=5,
    )
    axis.axhline(0, color="#666666", linewidth=1.1, linestyle="--")
    idx = int(np.where(K_VALUES == SELECTED_K)[0][0])
    axis.scatter([SELECTED_K], [macro_average[idx]], color="#222222", s=70, zorder=6)
    axis.annotate(
        f"$k$ escolhido: $k={SELECTED_K}$",
        xy=(SELECTED_K, macro_average[idx]),
        xytext=(7.6, -1.6),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1},
        fontsize=9,
    )

    axis.set_xlabel("Documentos utilizados na expansão ($k$)")
    axis.set_ylabel(r"Variação do nDCG@10 ($\times 100$) em relação ao baseline")
    axis.set_xticks(K_VALUES)
    axis.set_ylim(-7.0, 9.0)
    axis.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.5)
    axis.grid(axis="x", visible=False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    figure.tight_layout()

    output_dir = PROJECT_ROOT / "reports" / f"rfg_k_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "rfg_k_delta_ndcg10.png", dpi=300)
    figure.savefig(output_dir / "rfg_k_delta_ndcg10.pdf")
    plt.close(figure)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
