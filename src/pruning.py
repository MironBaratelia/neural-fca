from itertools import combinations

import numpy as np
from sklearn.metrics import f1_score


RANDOM_DRAWS = 300
LOSS_TOLERANCE = 0.01


def compare_pruning(net, xv, xt, yt, gates, thresholds, seed):
    val_source = net.forward(xv)[0]
    importance = np.array(
        [
            np.mean(np.abs(val_source - net.forward(xv, omit=j)[0]))
            for j in range(len(gates))
        ]
    )
    order = np.argsort(-importance, kind="stable")
    rng = np.random.default_rng(seed)
    cache = {}

    def score(keep):
        logits = net.prune(np.sort(keep)).forward(xt)[0]
        return f1_score(yt, logits >= 0, zero_division=0)

    rows = []
    draws = []
    for threshold in thresholds:
        keep = np.flatnonzero(gates >= threshold)
        n = len(keep)
        if n not in cache:
            masks = (
                [np.arange(n)]
                if n in (0, len(gates))
                else [
                    rng.choice(len(gates), n, replace=False)
                    for _ in range(RANDOM_DRAWS)
                ]
            )
            cache[n] = np.array([score(mask) for mask in masks])
            draws.extend(
                dict(kept=n, draw=i, f1=float(f1)) for i, f1 in enumerate(cache[n], 1)
            )
        random = cache[n]
        gate_f1 = score(keep)
        lo, med, hi = np.quantile(random, [0.1, 0.5, 0.9])
        rows.append(
            dict(
                threshold=threshold,
                kept=n,
                gate_f1=gate_f1,
                ablation_f1=score(order[:n]),
                random_draws=len(random),
                random_p10=lo,
                random_median=med,
                random_p90=hi,
                random_at_least_gate=np.mean(random >= gate_f1),
            )
        )
    return rows, draws


def choose_threshold(source_loss, trials):
    # The unpruned source is always eligible. Use validation BCE only.
    eligible = [r for r in trials if r["val_loss"] <= source_loss + LOSS_TOLERANCE]
    return min(eligible, key=lambda r: (r["kept"], r["val_loss"], r["threshold"]))


def concept_stats(pool, selected, positive, levels):
    purity = np.mean(
        [
            max((c.extent & positive).bit_count(), (c.extent & ~positive).bit_count())
            / c.extent.bit_count()
            for c in selected
        ]
    )
    overlap = [
        (a.extent & b.extent).bit_count() / (a.extent | b.extent).bit_count()
        for a, b in combinations(selected, 2)
    ]
    stats = dict(
        mean_intent=np.mean([len(c.intent) for c in selected]),
        mean_purity=purity,
        mean_extent_jaccard=np.mean(overlap) if overlap else 0.0,
    )
    for k in range(1, levels + 1):
        stats[f"pool_level_{k}"] = sum(len(c.intent) == k for c in pool)
        stats[f"selected_level_{k}"] = sum(len(c.intent) == k for c in selected)
    return stats
