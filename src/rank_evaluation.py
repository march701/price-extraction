"""Shared calibration and aggregate reporting for ranked predictions."""
import math
from collections import Counter

from .metrics import NONE, VERTICALS, exact_f1


def select_threshold(rows, scores):
    """Sweep exact margin cutoffs on calibration data and optimize macro-F1."""
    totals = Counter(row["vertical"] for row in rows if row["target"] != NONE)
    predicted, correct = Counter(), Counter()
    best_macro, threshold = 0.0, math.inf
    order = sorted(
        (i for i, (margin, _) in enumerate(scores) if math.isfinite(margin)),
        key=lambda i: scores[i][0], reverse=True,
    )
    for position, i in enumerate(order):
        margin, price = scores[i]
        row = rows[i]
        vertical = row["vertical"]
        predicted[vertical] += 1
        correct[vertical] += row["target"] == price
        if position + 1 < len(order) and scores[order[position + 1]][0] == margin:
            continue
        macro = sum(
            2 * correct[v] / (totals[v] + predicted[v]) if totals[v] + predicted[v] else 0
            for v in VERTICALS
        ) / len(VERTICALS)
        if macro > best_macro:
            best_macro, threshold = macro, margin
    return threshold, best_macro


def report(name, rows, predictions):
    scores, macro = exact_f1(
        (row["vertical"], row["target"], price) for row, price in zip(rows, predictions)
    )
    for vertical in VERTICALS:
        pairs = [(r["target"], p) for r, p in zip(rows, predictions) if r["vertical"] == vertical]
        print(
            name, vertical, f"{scores[vertical]:.6f}",
            sum(t == NONE and p != NONE for t, p in pairs),
            sum(t != NONE and p == NONE for t, p in pairs),
            sum(t != NONE and p != NONE and t != p for t, p in pairs),
        )
    print(name, "macro", f"{macro:.6f}")
