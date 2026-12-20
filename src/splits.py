"""Deterministic grouped train, calibration, and holdout splitting."""
from collections import Counter, defaultdict
import random

from .metrics import NONE


def dialogue_key(row):
    return tuple(
        (m["side"], " ".join(m["text"].casefold().split())) for m in row["messages"]
    )


def grouped_split(rows, seed=42, fraction=0.2):
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        for key in (("id", row["chat_id"]), ("dialogue", dialogue_key(row))):
            parent[root(i)] = root(first.setdefault(key, i))

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)

    strata = defaultdict(list)
    for group in groups.values():
        labels = Counter((rows[i]["vertical"], rows[i]["target"] != NONE) for i in group)
        stratum = min(labels, key=lambda label: (-labels[label], label))
        strata[stratum].append(group)

    rng = random.Random(seed)
    holdout = set()
    for stratum in sorted(strata):
        bucket = strata[stratum]
        rng.shuffle(bucket)
        for group in bucket[:round(len(bucket) * fraction)]:
            holdout.update(group)
    return (
        [row for i, row in enumerate(rows) if i not in holdout],
        [row for i, row in enumerate(rows) if i in holdout],
    )
