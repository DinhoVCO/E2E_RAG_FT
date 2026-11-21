"""Recuperación sin expansión en validación y test (observación 1.4 de la banca).

Recalcula el nDCG@10 del recuperador base (Qwen3-Embedding-4B, sin expansión)
a partir de las recuperaciones ya guardadas, sin cómputo nuevo. Sirve como
línea base en la partición de validación para elegir k del RFG sin mirar el
test (capítulo 5).

Fuentes:
  - Recuperación: datasets/retrieved_inmemory/<dataset>/vllm-offline-b128*/<split>/retrieved_docs.json
  - Qrels: datasets de Hugging Face DinoStackAI/* (caché local, modo offline).

La partición de test sirve de control: el valor recalculado debe coincidir con
la línea base de MTEB reportada en la tesis (columna ndcg10_tesis).

Uso:
    uv run python scripts/analysis/rfg_baseline_dev.py
Salida:
    reports/k_selection_dev/{baseline_sin_expansion.csv, baseline_sin_expansion.md}
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from datasets import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "k_selection_dev"
SPLITS = ("dev", "test")

# dataset -> (repo HF, carpeta de recuperación base, etiqueta, nDCG@10 test en la tesis)
DATASETS = {
    "bioasq-resplit": (
        "DinoStackAI/bioasq-rag-13b-resplit",
        "datasets/retrieved_inmemory/bioasq-resplit/vllm-offline-b128",
        "BioASQ-RAG",
        78.47,
    ),
    "narrativeqa": (
        "DinoStackAI/narrativeqa-rag",
        "datasets/retrieved_inmemory/narrativeqa/vllm-offline-b128",
        "NarrativeQA-RAG",
        74.37,
    ),
    "qasper": (
        "DinoStackAI/qasper-rag",
        "datasets/retrieved_inmemory/qasper/vllm-offline-b128-paper-scoped",
        "Qasper-RAG",
        56.84,
    ),
    "telco-dpr": (
        "DinoStackAI/telco-dpr-rag",
        "datasets/retrieved_inmemory/telco-dpr/vllm-offline-b128",
        "Telco-DPR-RAG",
        52.93,
    ),
}


def load_qrels(repo: str, split: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in load_dataset(repo, "qrels", split=split):
        score = int(row["score"])
        if score > 0:
            qrels[str(row["query_id"])][str(row["corpus_id"])] = score
    return qrels


def ndcg_at_10(rows: list[dict], qrels: dict[str, dict[str, int]]) -> float:
    """nDCG@10 medio sobre las consultas con al menos un documento relevante."""
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_query[str(row["query_id"])].append(row)
    scores = []
    for qid, rel in qrels.items():
        ranked = sorted(by_query.get(qid, []), key=lambda r: r["rank"])[:10]
        dcg = sum(rel.get(str(r["corpus_id"]), 0) / math.log2(i + 2) for i, r in enumerate(ranked))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        if idcg > 0:
            scores.append(dcg / idcg)
    return 100 * sum(scores) / len(scores)


def main() -> None:
    rows_out = []
    for ds, (repo, folder, label, thesis_test) in DATASETS.items():
        row = {"dataset": ds, "label": label}
        for split in SPLITS:
            retrieved = json.loads((ROOT / folder / split / "retrieved_docs.json").read_text())
            row[f"ndcg10_{split}"] = round(ndcg_at_10(retrieved, load_qrels(repo, split)), 2)
        row["ndcg10_tesis"] = thesis_test
        row["diff_test"] = round(row["ndcg10_test"] - thesis_test, 2)
        rows_out.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "label", "ndcg10_dev", "ndcg10_test", "ndcg10_tesis", "diff_test"]
    with (OUT / "baseline_sin_expansion.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    macro_dev = sum(r["ndcg10_dev"] for r in rows_out) / len(rows_out)
    lines = [
        "# Recuperación sin expansión: validación y test",
        "",
        "nDCG@10 (×100) del recuperador base sin expansión, recalculado desde las",
        "recuperaciones guardadas. La columna de test sirve de control frente a la tesis.",
        "",
        "| Dataset | Validación | Test recalculado | Test en la tesis | Diferencia |",
        "|---|---|---|---|---|",
    ]
    for r in rows_out:
        lines.append(
            f"| {r['label']} | {r['ndcg10_dev']:.2f} | {r['ndcg10_test']:.2f} | "
            f"{r['ndcg10_tesis']:.2f} | {r['diff_test']:+.2f} |"
        )
    lines += ["", f"Macro en validación: {macro_dev:.2f}", ""]
    (OUT / "baseline_sin_expansion.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
