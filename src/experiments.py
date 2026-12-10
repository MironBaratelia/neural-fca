from dataclasses import dataclass, replace
from time import perf_counter
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .concepts import bits, concepts, ranking
from .config import ABLATIONS, BASELINES, BUDGETS, NAMES, OUT, PENALTIES, THRESHOLDS
from .data import load, split
from .explain import explain
from .metrics import metrics
from .models import Network
from .pruning import compare_pruning, choose_threshold, concept_stats
from .scaling import scale


@dataclass(frozen=True)
class Fit:
    net: Network
    x: np.ndarray
    labels: list
    candidates: int
    lattice_s: float
    train_s: float
    epoch: int
    val_f1: float
    val_loss: float
    lr: float
    penalty: float
    curve: list

    def validation_key(self):
        return self.val_loss, -self.val_f1


def run():
    from scipy.special import expit, logit

    OUT.mkdir(exist_ok=True)
    rows, eda, cuts, curves, examples, budget_examples = [], [], [], [], {}, {}
    same_source, random_draws, validation_policy, profiles = [], [], [], []
    for name in NAMES:
        data, y, num, binary = load(name)
        eda.append(
            dict(
                dataset=name,
                rows=len(y),
                features=data.shape[1],
                positive=int(y.sum()),
                missing=int(data.isna().sum().sum()),
                numeric=len(num),
            )
        )
        for seed in (42, 43, 44):
            train, val, test = split(y, seed)
            yt, yv = y[train], y[val]
            pos = bits(yt)
            scaled, pools, ranks, fitted = {}, {}, {}, {}

            def context(bins, k):
                if bins not in scaled:
                    audit = []
                    x, labels = scale(data, train, num, binary, bins, y, audit)
                    scaled[bins] = x, labels
                    cuts.extend(
                        dict(
                            dataset=name,
                            seed=seed,
                            strategy=str(bins),
                            attributes=len(labels),
                            **cut,
                        )
                        for cut in audit
                    )
                x, labels = scaled[bins]
                key = (bins, k)
                if key not in pools:
                    start = perf_counter()
                    pool = concepts(x[train].astype(bool), k)
                    pools[key] = pool, perf_counter() - start
                return x, labels, *pools[key]

            def record(tag, model, n, res, threshold=None, selected=False):
                net, x = res.net, res.x
                union = 0
                for c in net.cs:
                    union |= c.extent
                stats = [
                    (
                        len(c.intent),
                        c.extent.bit_count(),
                        max(
                            (c.extent & pos).bit_count(), (c.extent & ~pos).bit_count()
                        ),
                    )
                    for c in net.cs
                ]
                gates = net.forward(x[val])[3]
                rows.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        model=model,
                        experiment=tag,
                        n=n,
                        actual_n=len(net.cs),
                        attributes=len(res.labels),
                        candidates=res.candidates,
                        edges=int(net.edge.sum()),
                        hidden_levels=len(net.groups),
                        params=net.size,
                        epoch=res.epoch,
                        val_f1=res.val_f1,
                        val_loss=res.val_loss,
                        lr=res.lr,
                        penalty=res.penalty,
                        threshold=threshold,
                        selected=selected,
                        train_s=res.train_s,
                        lattice_s=res.lattice_s,
                        coverage=union.bit_count() / len(train),
                        intent_size=np.mean([a for a, b, c in stats]) if stats else 0.0,
                        extent_size=np.mean([b for a, b, c in stats]) if stats else 0.0,
                        median_extent=np.median([b for a, b, c in stats])
                        if stats
                        else 0.0,
                        purity=np.mean([c / b for a, b, c in stats]) if stats else 0.0,
                        mean_gate=gates.mean() if gates.size else None,
                        below_point1=np.mean(gates < 0.1) if gates.size else None,
                        **metrics(y[test], expit(net.forward(x[test])[0])),
                    )
                )

            def fit(
                n,
                gated=False,
                bins=2,
                metric="f1",
                init="semantic",
                act="sigmoid",
                k=3,
                lr=0.01,
                penalty=0.01,
            ):
                key = n, gated, bins, metric, init, act, k, lr, penalty
                if key not in fitted:
                    x, labels, pool, lattice_s = context(bins, k)
                    rank_key = bins, k, metric
                    if rank_key not in ranks:
                        ranks[rank_key] = ranking(pool, yt, metric)
                    cs = ranks[rank_key][:n]
                    net = Network(cs, yt, seed, gated, init, act)
                    elapsed, ep, f1, loss, curve = net.fit(
                        x[train], yt, x[val], yv, lr=lr, penalty=penalty
                    )
                    fitted[key] = Fit(
                        net=net,
                        x=x,
                        labels=labels,
                        candidates=len(pool),
                        lattice_s=lattice_s,
                        train_s=elapsed,
                        epoch=ep,
                        val_f1=f1,
                        val_loss=loss,
                        lr=lr,
                        penalty=penalty,
                        curve=curve,
                    )
                return fitted[key]

            x, labels, _, _ = context(2, 3)
            clfs = [
                LogisticRegression(max_iter=1000),
                KNeighborsClassifier(n_neighbors=5),
                DecisionTreeClassifier(max_depth=5, random_state=seed),
                RandomForestClassifier(n_estimators=100, random_state=seed),
            ]
            for kind, clf in zip(BASELINES, clfs):
                start = perf_counter()
                clf.fit(x[train], yt)
                rows.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        model=kind,
                        experiment="Main",
                        n=0,
                        train_s=perf_counter() - start,
                        **metrics(y[test], clf.predict_proba(x[test])[:, 1]),
                    )
                )

            for n in BUDGETS:
                for gated in (False, True):
                    res = fit(n, gated)
                    record("Main", "Gated FCA" if gated else "Neural FCA", n, res)
                    if gated:
                        profiles.append(
                            dict(
                                dataset=name,
                                seed=seed,
                                n=n,
                                **concept_stats(context(2, 3)[2], res.net.cs, pos, 3),
                            )
                        )
                    if seed == 42 and gated:
                        net = res.net
                        budget_examples.setdefault(name, {})[n] = [
                            dict(
                                intent=[labels[i] for i in c.intent],
                                extent=c.extent.bit_count(),
                                disease_or_risk=(c.extent & pos).bit_count()
                                / c.extent.bit_count(),
                                term=float(net.params[3][j]),
                            )
                            for j, c in enumerate(net.cs)
                        ]
                        if n == 10:
                            examples[name] = explain(
                                net,
                                x,
                                y,
                                test,
                                labels,
                                clfs[2],
                                clfs[0],
                                yt,
                                2 if name == "heart" else 1,
                            )
            ref = []
            for tag, bins, metric, init, act, k, lr in ABLATIONS:
                res = fit(15, False, bins, metric, init, act, k, lr)
                if tag == "Reference" or tag.startswith("LR "):
                    ref.append(res)
                record(tag, "Neural FCA", 15, res)
            chosen = min(ref, key=Fit.validation_key)
            lr = chosen.lr
            if seed == 42:
                curves.extend(
                    dict(
                        dataset=name,
                        seed=seed,
                        lr=lr,
                        checkpoint=chosen.epoch,
                        epoch=ep,
                        train_loss=tl,
                        validation_loss=vl,
                    )
                    for ep, tl, vl in chosen.curve
                )
            sweep = [fit(30, True, lr=lr, penalty=p) for p in PENALTIES]
            best = min(sweep, key=Fit.validation_key)
            for res in sweep:
                record("Gate sweep", "Gated FCA", 30, res, selected=res is best)
            net, x = best.net, best.x
            gates = net.forward(x[val])[3]
            identity = dict(dataset=name, seed=seed)
            controls, draws = compare_pruning(
                net, x[val], x[test], y[test], gates, THRESHOLDS, seed
            )
            same_source.extend(dict(**identity, **r) for r in controls)
            random_draws.extend(dict(**identity, **r) for r in draws)
            trials = [dict(threshold=0.0, kept=len(net.cs), val_loss=best.val_loss)]
            for threshold in THRESHOLDS:
                keep = np.flatnonzero(gates >= threshold)
                pruned = net.prune(keep)
                logits = pruned.forward(x[val])[0]
                f1 = f1_score(yv, logits >= 0, zero_division=0)
                loss = np.mean(np.logaddexp(0, logits) - yv * logits)
                trials.append(dict(threshold=threshold, kept=len(keep), val_loss=loss))
                pruned_fit = replace(best, net=pruned, val_f1=f1, val_loss=loss)
                record("Pruning", "Pruned FCA", 30, pruned_fit, threshold=threshold)
                if len(keep):
                    matched = fit(len(keep), lr=lr, penalty=0.01)
                    record(
                        "Pruning", "Small FCA", len(keep), matched, threshold=threshold
                    )
                else:
                    start = perf_counter()
                    constant = net.prune(keep)
                    constant.params[4][0] = logit(yt.mean())
                    fit_s = perf_counter() - start
                    vl = constant.forward(x[val])[0]
                    vf1 = f1_score(yv, vl >= 0, zero_division=0)
                    vloss = np.mean(np.logaddexp(0, vl) - yv * vl)
                    matched = replace(
                        best,
                        net=constant,
                        train_s=fit_s,
                        epoch=0,
                        val_f1=vf1,
                        val_loss=vloss,
                        penalty=0.0,
                    )
                    record("Pruning", "Small FCA", 0, matched, threshold=threshold)
            choice = choose_threshold(best.val_loss, trials)
            keep = np.flatnonzero(gates >= choice["threshold"])
            model = net.prune(keep)
            validation_policy.append(
                dict(
                    **identity,
                    **choice,
                    source_val_loss=best.val_loss,
                    source_f1=metrics(y[test], expit(net.forward(x[test])[0]))["f1"],
                    **metrics(y[test], expit(model.forward(x[test])[0])),
                )
            )
            print(f"{name} / seed {seed}: complete", flush=True)
    for name, values in (
        ("runs", rows),
        ("datasets", eda),
        ("cuts", cuts),
        ("curves", curves),
        ("same_source", same_source),
        ("random_draws", random_draws),
        ("validation_policy", validation_policy),
        ("concept_profiles", profiles),
    ):
        pd.DataFrame(values).to_csv(OUT / f"{name}.csv", index=False)
    for name, values in (
        ("explanations", examples),
        ("budget_examples", budget_examples),
    ):
        (OUT / f"{name}.json").write_text(json.dumps(values, indent=2))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
