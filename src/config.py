from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "results"
NAMES = {"heart": "Cleveland Heart Disease", "credit": "German Credit"}

BASELINES = ("Logistic regression", "5-NN", "Decision tree", "Random forest")
BUDGETS = (5, 10, 20, 30)
PENALTIES = (0.01, 0.1, 0.5, 1.0)
THRESHOLDS = (0.1, 0.25, 0.5, 0.75)
ABLATIONS = (
    ("Reference", 2, "f1", "semantic", "sigmoid", 3, 0.01),
    ("Random init", 2, "f1", "random", "sigmoid", 3, 0.01),
    ("Extent ratio", 2, "f1", "extent ratio", "sigmoid", 3, 0.01),
    ("Terciles", 3, "f1", "semantic", "sigmoid", 3, 0.01),
    ("MDL", "MDL", "f1", "semantic", "sigmoid", 3, 0.01),
    ("Purity", 2, "purity", "semantic", "sigmoid", 3, 0.01),
    *[
        (f"Alpha {a:g}", 2, a, "semantic", "sigmoid", 3, 0.01)
        for a in (0.25, 0.5, 0.75)
    ],
    ("ReLU", 2, "f1", "semantic", "relu", 3, 0.01),
    ("GELU", 2, "f1", "semantic", "gelu", 3, 0.01),
    ("k=2", 2, "f1", "semantic", "sigmoid", 2, 0.01),
    ("k=4", 2, "f1", "semantic", "sigmoid", 4, 0.01),
    *[(f"LR {lr:g}", 2, "f1", "semantic", "sigmoid", 3, lr) for lr in (0.003, 0.03)],
)
