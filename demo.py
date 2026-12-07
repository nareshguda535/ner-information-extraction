"""End-to-end demo: extract entities from every sample document and score
entity-level precision / recall / F1 against gold.json (exact text + label
match, counted with multiplicity).

    python demo.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from extractor import get_extractor

ROOT = Path(__file__).parent


def score(predicted: list[dict], gold: list[dict]) -> tuple[int, int, int]:
    pred_counts = Counter((e["text"], e["label"]) for e in predicted)
    gold_counts = Counter((e["text"], e["label"]) for e in gold)
    tp = sum((pred_counts & gold_counts).values())
    return tp, sum(pred_counts.values()) - tp, sum(gold_counts.values()) - tp


def main() -> None:
    engine_name, extract = get_extractor()
    print(f"Engine: {engine_name}\n")
    gold_all = json.loads((ROOT / "gold.json").read_text())

    total_tp = total_fp = total_fn = 0
    for doc_name in sorted(gold_all):
        text = (ROOT / "sample_docs" / doc_name).read_text().strip()
        predicted = extract(text)
        print(f"--- {doc_name} ---")
        for ent in predicted:
            print(f"  {ent['label']:<7} {ent['text']}")
        tp, fp, fn = score(predicted, gold_all[doc_name])
        total_tp += tp
        total_fp += fp
        total_fn += fn
        print(f"  -> TP={tp} FP={fp} FN={fn}\n")

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"Entity-level scores ({engine_name}):")
    print(f"  precision={precision:.4f}  recall={recall:.4f}  F1={f1:.4f}")
    print("Demo complete.")


if __name__ == "__main__":
    main()
