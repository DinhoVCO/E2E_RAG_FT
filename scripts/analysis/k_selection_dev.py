"""Selección de k en validación frente a test (observación 1.4 de la banca).

Reúne los nDCG@10 de MTEB para el RFG (base/base, consulta concatenada) y para
los embeddings cientes de contexto (512 tokens por documento, sin truncamiento
total), en las particiones dev y test, y compara tres reglas de selección de k:

  - test-oracle:   k con mejor nDCG@10 en test (lo que usó la disertación).
  - dev:           k con mejor nDCG@10 en dev, evaluado en test.
  - lodo-test:     k con mejor promedio en test de los otros tres datasets
                   (leave-one-dataset-out), evaluado en el dataset excluido.

Uso:
    uv run python scripts/analysis/k_selection_dev.py
Salida:
    reports/k_selection_dev/{k_grid.csv, selection.csv, resumen.md}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "k_selection_dev"
KS = (1, 3, 5, 7, 10)
DATASETS = ("bioasq-resplit", "narrativeqa", "qasper", "telco-dpr")
LABEL = {
    "bioasq-resplit": "BioASQ-RAG",
    "narrativeqa": "NarrativeQA-RAG",
    "qasper": "Qasper-RAG",
    "telco-dpr": "Telco-DPR-RAG",
}
MODEL_DIR = "results/Qwen__Qwen3-Embedding-4B"


def _ndcg(path: Path, split: str) -> float:
    data = json.loads(path.read_text())
    return 100 * float(data["scores"][split][0]["ndcg_at_10"])


def _single_json(folder: Path) -> Path:
    files = [p for p in folder.glob("*.json") if p.name != "model_meta.json"]
    if len(files) != 1:
        raise FileNotFoundError(f"Esperaba 1 JSON de resultados en {folder}, hay {len(files)}")
    return files[0]


def rfg_path(ds: str, k: int, split: str) -> Path:
    suffix = "-dev" if split == "dev" else ""
    rev = f"rfg-{ds}-emb-base-gen-base-concat-k{k}{suffix}"
    return _single_json(ROOT / "results/mteb/rfg" / ds / MODEL_DIR / rev)


def ctx_path(ds: str, k: int, split: str) -> Path:
    if split == "dev":
        base = ROOT / "results/mteb/context_512_notrunc_dev" / ds / f"Qwen3-Emb-4b-lora-ctx-{ds}"
        rev = f"ctx-lora-{ds}-k{k}-512-notrunc-dev"
    else:
        base = ROOT / "results/mteb/context_512_notrunc" / ds / f"Qwen3-Emb-4b-lora-ctx-{ds}"
        rev = f"ctx-lora-{ds}-k{k}-512-notrunc"
    return _single_json(base / MODEL_DIR / rev)


def collect(method: str) -> dict[tuple[str, int, str], float]:
    finder = rfg_path if method == "RFG" else ctx_path
    grid = {}
    for ds in DATASETS:
        for k in KS:
            for split in ("dev", "test"):
                grid[(ds, k, split)] = _ndcg(finder(ds, k, split), split)
    return grid


def argmax_k(scores: dict[int, float]) -> int:
    # En empate se elige el menor k (menos contexto, menor costo).
    best = max(scores.values())
    return min(k for k, v in scores.items() if abs(v - best) < 1e-9)


def select(grid: dict[tuple[str, int, str], float]) -> list[dict]:
    rows = []
    macro = lambda split, dss: {k: sum(grid[(d, k, split)] for d in dss) / len(dss) for k in KS}
    k_macro_test = argmax_k(macro("test", DATASETS))
    k_macro_dev = argmax_k(macro("dev", DATASETS))
    for ds in DATASETS:
        test = {k: grid[(ds, k, "test")] for k in KS}
        dev = {k: grid[(ds, k, "dev")] for k in KS}
        others = [d for d in DATASETS if d != ds]
        rules = {
            "test-oracle (por dataset)": argmax_k(test),
            "dev (por dataset)": argmax_k(dev),
            "test-oracle (macro)": k_macro_test,
            "dev (macro)": k_macro_dev,
            "lodo-test": argmax_k(macro("test", others)),
        }
        for rule, k in rules.items():
            rows.append({
                "dataset": ds,
                "regla": rule,
                "k": k,
                "ndcg10_test": round(test[k], 2),
                "perdida_vs_oracle": round(test[k] - max(test.values()), 2),
            })
    return rows


def write_outputs(results: dict[str, tuple[dict, list[dict]]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "k_grid.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metodo", "dataset", "k", "ndcg10_dev", "ndcg10_test"])
        for method, (grid, _) in results.items():
            for ds in DATASETS:
                for k in KS:
                    w.writerow([method, ds, k, round(grid[(ds, k, "dev")], 2), round(grid[(ds, k, "test")], 2)])
    with (OUT / "selection.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metodo", "dataset", "regla", "k", "ndcg10_test", "perdida_vs_oracle"])
        w.writeheader()
        for method, (_, rows) in results.items():
            for r in rows:
                w.writerow({"metodo": method, **r})

    lines = ["# Selección de k: validación frente a test", ""]
    for method, (grid, rows) in results.items():
        lines += [f"## {method}", "", "nDCG@10 (×100) por k, dev / test:", ""]
        lines.append("| k | " + " | ".join(LABEL[d] for d in DATASETS) + " | Macro dev | Macro test |")
        lines.append("|---" * (len(DATASETS) + 3) + "|")
        for k in KS:
            cells = [f"{grid[(d, k, 'dev')]:.2f} / {grid[(d, k, 'test')]:.2f}" for d in DATASETS]
            md = sum(grid[(d, k, "dev")] for d in DATASETS) / len(DATASETS)
            mt = sum(grid[(d, k, "test")] for d in DATASETS) / len(DATASETS)
            lines.append(f"| {k} | " + " | ".join(cells) + f" | {md:.2f} | {mt:.2f} |")
        lines += ["", "k elegido y nDCG@10 en test (pérdida frente al mejor k de test):", ""]
        rules = list(dict.fromkeys(r["regla"] for r in rows))
        lines.append("| Regla | " + " | ".join(LABEL[d] for d in DATASETS) + " | Pérdida media |")
        lines.append("|---" * (len(DATASETS) + 2) + "|")
        for rule in rules:
            sel = [r for r in rows if r["regla"] == rule]
            cells = [f"k={r['k']}: {r['ndcg10_test']:.2f} ({r['perdida_vs_oracle']:+.2f})" for r in sel]
            loss = sum(r["perdida_vs_oracle"] for r in sel) / len(sel)
            lines.append(f"| {rule} | " + " | ".join(cells) + f" | {loss:+.2f} |")
        lines.append("")
    (OUT / "resumen.md").write_text("\n".join(lines))


def main() -> None:
    results = {}
    for method in ("RFG", "Embeddings con contexto"):
        grid = collect(method)
        results[method] = (grid, select(grid))
    write_outputs(results)
    print((OUT / "resumen.md").read_text())


if __name__ == "__main__":
    main()
