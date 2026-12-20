"""Evaluate a frozen QA checkpoint and its saved cutoffs on labeled data."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .predict_qa import apply_threshold, score
from .metrics import NONE, VERTICALS, exact_f1


def run(path, checkpoint):
    settings = json.loads((checkpoint / "experiment.json").read_text(encoding="utf-8"))
    csv.field_size_limit(10**8)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))

    torch.set_float32_matmul_precision(settings["float32_matmul_precision"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True).to("cuda")
    scores = score(model, tokenizer, rows)
    predicted = apply_threshold(scores, settings["threshold"])
    labeled = [(row["vertical"], row["target"], price) for row, price in zip(rows, predicted, strict=True)]
    f1, macro = exact_f1(labeled)
    false_prices = Counter(v for v, target, price in labeled if target == NONE and price != NONE)
    print("vertical f1 false_prices")
    for vertical in VERTICALS:
        print(vertical, f"{f1[vertical]:.6f}", false_prices[vertical])
    print("Macro-F1", f"{macro:.6f}", sum(false_prices.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint"))
    args = parser.parse_args()
    run(args.data, args.checkpoint)
