import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import NAMES, OUT
from .data import load, split
import pandas as pd
import numpy as np

BLUE, GREEN = "#245bcc", "#007b68"
INK = "#172a43"


def make_figures(runs):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.0), layout="constrained")
    for ax, (name, title) in zip(axs, NAMES.items()):
        main = runs[(runs.dataset == name) & (runs.experiment == "Main")]
        for kind, color in [("Neural FCA", BLUE), ("Gated FCA", GREEN)]:
            scores = main[main.model == kind].groupby("n").f1.agg(["mean", "std"])
            ax.errorbar(
                scores.index,
                scores["mean"],
                yerr=scores["std"],
                marker="o",
                capsize=3,
                lw=1.6,
                label=kind,
                color=color,
            )
        bases = main[main.n == 0].groupby("model").f1.mean()
        ax.axhline(bases.max(), color="#66758a", ls="--", lw=1, label="Best baseline")
        ax.set(
            xticks=[5, 10, 20, 30],
            xlabel="Selected concept budget",
            title=title,
            ylim=(0, 1),
        )
        ax.grid(axis="y", alpha=0.18)
    axs[0].set_ylabel("Test F1 · mean ± SD")
    axs[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT / "budget.png", dpi=210)
    plt.close(fig)

    examples = json.loads((OUT / "explanations.json").read_text())
    for name in NAMES:
        network(examples[name]["concepts"], OUT / f"network_{name}.png")
        exploratory(name)

    curves = pd.read_csv(OUT / "curves.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax, (name, title) in zip(axs, NAMES.items()):
        ds = curves[curves.dataset == name]
        ax.plot(ds.epoch, ds.train_loss, color=BLUE, label="Train BCE")
        ax.plot(ds.epoch, ds.validation_loss, color=GREEN, label="Validation BCE")
        ax.axvline(
            ds.checkpoint.iloc[0], ls="--", color="#66758a", label="Selected epoch"
        )
        ax.set(title=title, xlabel="Epoch", ylabel="Binary cross entropy")
    axs[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "loss.png", dpi=210)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    for ax, (name, title) in zip(axs, NAMES.items()):
        ds = runs[(runs.dataset == name) & (runs.experiment == "Pruning")]
        for model, color in [("Pruned FCA", GREEN), ("Small FCA", BLUE)]:
            q = ds[ds.model == model]
            ax.scatter(q.actual_n, q.f1, color=color, label=model, alpha=0.65)
        for _, pair in ds.groupby(["seed", "threshold"]):
            x = pair.actual_n.iloc[0]
            ax.plot([x, x], pair.f1, color="#b5c1d2", lw=0.7, zorder=0)
        ax.set(title=title, xlabel="Concepts kept", ylabel="Test F1", xlim=(-1, 31))
        ax.grid(axis="y", alpha=0.2)
    axs[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "pruning.png", dpi=210)
    plt.close(fig)


def network(cs, path):
    fig, ax = plt.subplots(figsize=(12, 6.3), layout="constrained")
    inputs = sorted({k for c in cs for k in c["input_weights"]})
    input_y = dict(zip(inputs, np.linspace(0.9, 0.09, len(inputs))))
    levels = sorted({len(c["intent"]) for c in cs})
    pos = {}
    for i, level in enumerate(levels):
        group = [c for c in cs if len(c["intent"]) == level]
        ys = np.linspace(0.89, 0.1, len(group)) if len(group) > 1 else [0.5]
        pos.update(
            {
                c["id"]: (0.35 + 0.43 * i / max(1, len(levels) - 1), y)
                for c, y in zip(group, ys)
            }
        )
    edges = []
    for c in cs:
        dest = pos[c["id"]]
        edges += [((0.265, input_y[k]), dest, w) for k, w in c["input_weights"].items()]
        edges += [(pos[int(p)], dest, w) for p, w in c["parent_weights"].items()]
        edges.append((dest, (0.97, 0.5), c["output_weight"]))
    max_w = max(abs(w) for _, _, w in edges)
    for src, dst, w in sorted(edges, key=lambda r: abs(r[2])):
        strength = abs(w) / max_w if max_w else 0
        ax.annotate(
            "",
            dst,
            src,
            arrowprops={
                "arrowstyle": "->",
                "shrinkA": 6,
                "shrinkB": 9,
                "lw": 0.55 + 2.0 * strength,
                "color": BLUE if w >= 0 else "#ad4f26",
                "alpha": 0.15 + 0.68 * strength,
            },
        )
    for key, y in input_y.items():
        ax.scatter([0.265], [y], s=28, color=INK, zorder=3)
        ax.text(0.25, y, key.replace("_", " "), ha="right", va="center", fontsize=8)
    for i, (x, y) in pos.items():
        ax.scatter([x], [y], s=240, color=GREEN, zorder=3)
        ax.text(
            x, y, f"C{i}", ha="center", va="center", color="white", fontsize=8, zorder=4
        )
    ax.scatter([0.97], [0.5], s=125, color=INK, zorder=3)
    ax.text(0.97, 0.56, "logit", ha="center", fontsize=10)
    ax.set(xlim=(0, 1.03), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("Binary inputs  /  concept cover graph  /  classifier")
    ax.text(
        0.03,
        0.015,
        "Blue: positive  |  Brown: negative  |  Thicker and darker: larger absolute weight",
        fontsize=9,
        transform=ax.transAxes,
    )
    fig.savefig(path, dpi=190)
    plt.close(fig)


def exploratory(name):
    data, y, num, _ = load(name)
    train, _, _ = split(y, 42)
    cat = [k for k in data if k not in num]
    for keys, tag in [(num, "numeric"), (cat, "categorical")]:
        fig, axs = plt.subplots(
            (len(keys) + 2) // 3,
            3,
            figsize=(12, 3.0 * ((len(keys) + 2) // 3)),
            squeeze=False,
            layout="constrained",
        )
        for k, ax in zip(keys, axs.flat):
            if tag == "numeric":
                tr = data[k].iloc[train].dropna()
                bins = np.histogram_bin_edges(tr, bins="auto")
                for label, color in [(0, BLUE), (1, GREEN)]:
                    ax.hist(
                        tr[y[tr.index] == label],
                        bins=bins,
                        alpha=0.46,
                        color=color,
                        label=str(label),
                    )
            else:
                df = pd.DataFrame({"level": data[k].iloc[train], "target": y[train]})
                rates = (
                    df.groupby("level").target.agg(["size", "mean"]).sort_values("mean")
                )
                ax.barh(range(len(rates)), rates["mean"], color=GREEN, alpha=0.7)
                ax.set(
                    yticks=range(len(rates)),
                    yticklabels=[
                        f"{str(a)[:27]} ({b})"
                        for a, b in zip(rates.index, rates["size"])
                    ],
                    xlim=(0, 1),
                )
                ax.tick_params(labelsize=7)
            ax.set_title(k.replace("_", " "), fontsize=10)
        for ax in list(axs.flat)[len(keys) :]:
            ax.axis("off")
        if tag == "numeric":
            axs.flat[0].legend(frameon=False, fontsize=8)
        fig.suptitle(
            NAMES[name]
            + (
                " - numeric distributions by class"
                if tag == "numeric"
                else " - positive rate by category (training count in brackets)"
            )
        )
        fig.savefig(OUT / f"eda_{name}_{tag}.png", dpi=140)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 2.3), layout="constrained")
    cnt = np.bincount(y[train], minlength=2)
    ax.bar(["Negative", "Positive"], cnt, color=[BLUE, GREEN])
    for j, v in enumerate(cnt):
        ax.text(j, v, f"{v}", ha="center", va="bottom")
    ax.set(
        title=NAMES[name] + " - class balance",
        ylabel="Training rows",
        ylim=(0, max(cnt) * 1.2),
    )
    fig.savefig(OUT / f"eda_{name}_balance.png", dpi=150)
    plt.close(fig)
