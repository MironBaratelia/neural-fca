import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR

# https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.doc
CODES = {
    "checking": (
        "negative balance",
        "0-199 DM",
        "200+ DM or salary assignment",
        "no checking account",
    ),
    "history": (
        "no prior credit or all repaid",
        "bank credits repaid",
        "current credits paid on time",
        "past delays",
        "critical account or external credits",
    ),
    "purpose": (
        "new car",
        "used car",
        "furniture",
        "radio or TV",
        "appliances",
        "repairs",
        "education",
        "vacation",
        "retraining",
        "business",
        "other purpose",
    ),
    "savings": (
        "under 100 DM",
        "100-499 DM",
        "500-999 DM",
        "1000+ DM",
        "unknown or none",
    ),
    "employment": ("unemployed", "under 1 year", "1-3 years", "4-6 years", "7+ years"),
    "status": (
        "divorced or separated man",
        "divorced, separated or married woman",
        "single man",
        "married or widowed man",
        "single woman",
    ),
    "debtors": ("none", "co-applicant", "guarantor"),
    "property": (
        "real estate",
        "savings agreement or insurance",
        "car or other",
        "unknown or none",
    ),
    "other_installment": ("bank", "store", "none"),
    "housing": ("rent", "own", "free"),
    "job": (
        "unemployed or unskilled nonresident",
        "unskilled resident",
        "skilled employee",
        "management or highly qualified",
    ),
    "telephone": ("none", "registered phone"),
    "foreign_worker": ("yes", "no"),
}

PREFIX = (
    "A1",
    "A3",
    "A4",
    "A6",
    "A7",
    "A9",
    "A10",
    "A12",
    "A14",
    "A15",
    "A17",
    "A19",
    "A20",
)


def decode(data):
    for (name, labels), prefix in zip(CODES.items(), PREFIX):
        start = 0 if name in ("history", "purpose") else 1
        src = data[name]
        data[name] = src.map(
            {prefix + str(i): label for i, label in enumerate(labels, start)}
        )
        assert data[name].notna().all(), name


def load(name):
    if name == "heart":
        cols = "age sex chest_pain resting_bp cholesterol fasting_sugar resting_ecg max_hr exercise_angina st_depression st_slope vessels thal diagnosis".split()
        num = "age resting_bp cholesterol max_hr st_depression vessels".split()
        binary = "sex fasting_sugar exercise_angina".split()
        data = pd.read_csv(
            DATA_DIR / "heart.txt", header=None, names=cols, na_values="?"
        )
        y = (data.pop("diagnosis") > 0).to_numpy(int)
        for col, labels in {
            "chest_pain": {
                1: "typical angina",
                2: "atypical angina",
                3: "non-anginal pain",
                4: "asymptomatic",
            },
            "resting_ecg": {0: "normal", 1: "ST-T abnormal", 2: "LV hypertrophy"},
            "st_slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
            "thal": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
        }.items():
            data[col] = data[col].map(labels)
    else:
        cols = "checking duration history purpose amount savings employment installment status debtors residence property age other_installment housing existing_credits job dependents telephone foreign_worker risk".split()
        num = "duration amount installment residence age existing_credits dependents".split()
        binary = []
        data = pd.read_csv(DATA_DIR / "credit.txt", sep=r"\s+", header=None, names=cols)
        y = (data.pop("risk") == 2).to_numpy(int)
        decode(data)
    expected = {"heart": (303, 139), "credit": (1000, 300)}
    assert (len(y), y.sum()) == expected[name]
    return data, y, num, binary


def split(y, seed):
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(
        dev, test_size=0.25, stratify=y[dev], random_state=seed
    )
    assert len(set(train) | set(val) | set(test)) == len(y)
    return train, val, test
