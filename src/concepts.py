from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Concept:
    intent: tuple
    extent: int


def bits(values):
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


def concepts(x, k=3):
    cols = [bits(col) for col in x.T]
    seen = set()
    res = []
    for size in range(1, k + 1):
        for group in combinations(range(len(cols)), size):
            extent = 0
            for j in group:
                extent |= cols[j]
            if not extent or extent in seen:
                continue
            seen.add(extent)
            intent = tuple(j for j, col in enumerate(cols) if col & extent == col)
            if len(intent) <= k:
                res.append(Concept(intent, extent))
    return res


def ranking(pool, y, metric="f1"):
    masks = [bits(y == c) for c in (0, 1)]
    n_classes = [m.bit_count() for m in masks]

    def score(c, label):
        tp = (c.extent & masks[label]).bit_count()
        size = c.extent.bit_count()
        if metric == "f1":
            return 2 * tp / (size + n_classes[label])
        if metric == "purity":
            return tp / size
        return metric * tp / size + (1 - metric) * tp / n_classes[label]

    lists = [
        sorted(pool, key=lambda c: (-score(c, label), len(c.intent), c.intent))
        for label in (0, 1)
    ]
    selected = []
    seen = set()
    cursors = [0, 0]
    for i in range(min(len(pool), 30)):
        label = 1 - i % 2
        ranked = lists[label]
        while cursors[label] < len(ranked) and ranked[cursors[label]] in seen:
            cursors[label] += 1
        if cursors[label] == len(ranked):
            break
        selected.append(ranked[cursors[label]])
        seen.add(selected[-1])
    return selected


def parents(cs):
    sets = [set(c.intent) for c in cs]
    return [
        tuple(
            i
            for i in range(j)
            if sets[i] < child
            and not any(sets[i] < mid < child for mid in sets[i + 1 : j])
        )
        for j, child in enumerate(sets)
    ]
