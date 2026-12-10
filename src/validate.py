import itertools
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from .concepts import concepts, parents, ranking
from .config import OUT, PENALTIES, THRESHOLDS
from .data import load, split
from .models import Network
from .pruning import RANDOM_DRAWS, LOSS_TOLERANCE, choose_threshold
from .scaling import mdl, scale


def gradients_and_pruning():
    x = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
    y = np.array([1, 0, 1, 0, 1])
    cs = concepts(x.astype(bool))
    assert len(ranking(cs[:1], y, 0.25)) == 1
    for activation in ("sigmoid", "relu", "gelu"):
        net = Network(cs, y, 3, True, "random", activation)
        net.params[2][:] = 0.7
        assert net.edge.any()
        loss, grad = net.loss_grad(x, y, 0.5)
        for p, g in zip(net.params, grad):
            for idx in np.ndindex(p.shape):
                if (
                    p is net.params[0]
                    and not net.mask[idx]
                    or p is net.params[1]
                    and not net.edge[idx]
                ):
                    continue
                old = p[idx]
                p[idx] = old + 1e-6
                plus = net.loss_grad(x, y, 0.5)[0]
                p[idx] = old - 1e-6
                minus = net.loss_grad(x, y, 0.5)[0]
                p[idx] = old
                assert np.isclose((plus - minus) / 2e-6, g[idx], atol=2e-8)
        keep = np.delete(np.arange(len(cs)), 1)
        pruned = net.prune(keep)
        assert np.allclose(net.forward(x, omit=1)[0], pruned.forward(x)[0])
        assert np.allclose(
            net.forward(x)[0], net.prune(np.arange(len(cs))).forward(x)[0]
        )
        assert np.allclose(
            net.prune(np.array([], dtype=int)).forward(x)[0], net.params[4][0]
        )
    net = Network(cs, y, 3, True)
    source = net.forward(x)[0]
    net.params[5][0] = np.log(1 / 99)
    net.params[1][0] *= 90
    net.params[3][0] *= 90
    assert np.allclose(net.forward(x)[0], source)
    z = np.arange(40, dtype=float)
    assert mdl(z, (z >= 20).astype(int)) == [19.5]
    assert mdl(z, np.zeros(len(z))) == []


def verify():
    gradients_and_pruning()
    rng = np.random.default_rng(9)
    for _ in range(20):
        x = rng.random((6, 5)) > 0.55
        x = x[:, x.any(0) & ~x.all(0)]
        expected = set()
        for flags in itertools.product((False, True), repeat=x.shape[1]):
            extent = np.any(x[:, flags], axis=1)
            closure = tuple(np.flatnonzero(np.all(~x | extent[:, None], axis=0)))
            if extent.any() and len(closure) <= 3:
                expected.add(closure)
        actual = sorted(concepts(x), key=lambda c: (len(c.intent), c.intent))
        assert {c.intent for c in actual} == expected and len(actual) == len(expected)
        for i, ps in enumerate(parents(actual)):
            for p in ps:
                a, b = set(actual[p].intent), set(actual[i].intent)
                assert a < b and not any(a < set(c.intent) < b for c in actual)
        if not actual:
            continue
        net = Network(actual, np.arange(len(x)) % 2, 42, gated=True)
        assert np.all(net.params[0][net.mask == 0] == 0)
        assert np.all(net.params[1][net.edge == 0] == 0)

    results = pd.read_csv(OUT / "runs.csv")
    assert len(results) == 234
    assert (results.groupby(["dataset", "seed"]).size() == 39).all()
    assert not results.duplicated(
        ["dataset", "seed", "model", "experiment", "n", "penalty", "threshold"]
    ).any()
    nn = results[results.candidates.notna()]
    assert (nn.actual_n >= 0).all() and (nn.actual_n <= nn.n).all()
    assert (
        nn[["f1", "accuracy", "precision", "recall", "auc", "coverage"]]
        .apply(lambda s: s.between(0, 1).all())
        .all()
    )
    for _, sweep in results[results.experiment == "Gate sweep"].groupby(
        ["dataset", "seed"]
    ):
        assert set(sweep.penalty) == set(PENALTIES)
        winner = sweep[sweep.selected == True]
        assert len(winner) == 1 and winner.val_loss.iloc[0] == sweep.val_loss.min()
        assert sweep.below_point1.between(0, 1).all()
    pruning = results[results.experiment == "Pruning"]
    assert set(pruning.threshold) == set(THRESHOLDS)
    for _, pair in pruning.groupby(["dataset", "seed", "threshold"]):
        assert (
            set(pair.model) == {"Pruned FCA", "Small FCA"}
            and pair.actual_n.nunique() == 1
        )
    for _, pruned in pruning[pruning.model == "Pruned FCA"].groupby(
        ["dataset", "seed"]
    ):
        assert pruned.sort_values("threshold").actual_n.is_monotonic_decreasing
    controls = pd.read_csv(OUT / "same_source.csv")
    samples = pd.read_csv(OUT / "random_draws.csv")
    assert (
        len(controls) == 24
        and not controls.duplicated(["dataset", "seed", "threshold"]).any()
    )
    published = pruning[pruning.model == "Pruned FCA"]
    joined = published.merge(
        controls, on=["dataset", "seed", "threshold"], validate="one_to_one"
    )
    assert len(joined) == 24
    assert np.allclose(joined.f1, joined.gate_f1) and np.array_equal(
        joined.actual_n, joined.kept
    )
    lookup = {
        key: block.f1.to_numpy()
        for key, block in samples.groupby(["dataset", "seed", "kept"])
    }
    assert len(lookup) == len(controls.drop_duplicates(["dataset", "seed", "kept"]))
    for row in controls.itertuples():
        vals = lookup[row.dataset, row.seed, row.kept]
        assert (
            len(vals)
            == row.random_draws
            == (1 if row.kept in (0, 30) else RANDOM_DRAWS)
        )
        assert np.allclose(
            np.quantile(vals, [0.1, 0.5, 0.9]),
            [row.random_p10, row.random_median, row.random_p90],
        )
        assert np.isclose(
            np.mean(vals >= row.gate_f1 - 1e-14), row.random_at_least_gate
        )
        assert 0 <= row.ablation_f1 <= 1
        if row.kept in (0, 30):
            assert np.isclose(row.ablation_f1, row.gate_f1) and np.isclose(
                vals[0], row.gate_f1
            )
    policy = pd.read_csv(OUT / "validation_policy.csv")
    assert len(policy) == 6 and not policy.duplicated(["dataset", "seed"]).any()
    selected_models = results[
        (results.experiment == "Gate sweep") & (results.selected == True)
    ]
    for row in policy.itertuples():
        source = selected_models[
            (selected_models.dataset == row.dataset)
            & (selected_models.seed == row.seed)
        ].iloc[0]
        rs = published[
            (published.dataset == row.dataset) & (published.seed == row.seed)
        ]
        trials = [dict(threshold=0.0, kept=30, val_loss=source.val_loss)]
        trials.extend(
            dict(threshold=r.threshold, kept=r.actual_n, val_loss=r.val_loss)
            for r in rs.itertuples()
        )
        choice = choose_threshold(source.val_loss, trials)
        assert (row.threshold, row.kept) == (choice["threshold"], choice["kept"])
        assert np.isclose(row.val_loss, choice["val_loss"])
        assert np.isclose(row.source_val_loss, source.val_loss)
        assert row.val_loss <= source.val_loss + LOSS_TOLERANCE + 1e-12
        target = (
            source if row.threshold == 0 else rs[rs.threshold == row.threshold].iloc[0]
        )
        assert np.isclose(row.f1, target.f1) and np.isclose(row.source_f1, source.f1)
    profiles = pd.read_csv(OUT / "concept_profiles.csv")
    assert (
        len(profiles) == 24 and not profiles.duplicated(["dataset", "seed", "n"]).any()
    )
    for prefix, total in (("selected", profiles.n), ("pool", None)):
        counts = profiles[[f"{prefix}_level_{k}" for k in (1, 2, 3)]].sum(axis=1)
        if total is not None:
            assert np.array_equal(counts, total)
        else:
            assert (counts >= profiles.n).all()
    for col in ("mean_purity", "mean_extent_jaccard"):
        assert profiles[col].between(0, 1).all()
    curves = pd.read_csv(OUT / "curves.csv")
    assert (
        set(curves.dataset) == {"heart", "credit"}
        and curves.checkpoint.between(1, 5000).all()
    )
    for name in ("heart", "credit"):
        data, y, num, binary = load(name)
        for seed in (42, 43, 44):
            tr, val, te = split(y, seed)
            assert len(set(tr) | set(val) | set(te)) == len(y)
            for strategy in (2, 3, "MDL"):
                x, labels = scale(data, tr, num, binary, strategy, y)
                x2, labels2 = scale(
                    data.iloc[tr].reset_index(drop=True),
                    np.arange(len(tr)),
                    num,
                    binary,
                    strategy,
                    y[tr],
                )
                assert labels == labels2 and np.array_equal(x[tr], x2)
                shuffled = y.copy()
                shuffled[te] = 1 - shuffled[te]
                x3, names = scale(data, tr, num, binary, strategy, shuffled)
                assert labels == names and np.array_equal(x, x3)

    archive = json.loads((OUT / "explanations.json").read_text())
    assert [len(archive[k]["objects"]) for k in ("heart", "credit")] == [2, 1]
    for ex in archive.values():
        for row in ex["objects"]:
            h = row["activations"]
            for c in ex["concepts"]:
                i = c["id"] - 1
                pre = c["bias"] + sum(
                    w for f, w in c["input_weights"].items() if f in row["active"]
                )
                pre += sum(h[int(j) - 1] * w for j, w in c["parent_weights"].items())
                assert np.isclose(h[i], expit(pre) * c["gate"])
                assert np.isclose(row["contributions"][i], h[i] * c["output_weight"])
            assert np.isclose(row["bias"] + sum(row["contributions"]), row["logit"])
            assert np.isclose(
                row["lr_bias"] + sum(row["lr_contributions"].values()), row["lr_logit"]
            )
    print(
        "Validated 234 runs, train-only bins, exact closures, gradients, same-source controls, validation selection and three traces."
    )


if __name__ == "__main__":
    verify()
