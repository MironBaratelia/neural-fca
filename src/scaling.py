import numpy as np
from scipy.special import xlogy


def entropy(p):
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2)


def mdl(values, labels):
    ix = np.argsort(values, kind="stable")
    x, y = values[ix], labels[ix]

    def split(x, y):
        n = len(y)
        h = entropy(y.mean())
        ix = np.flatnonzero(x[:-1] < x[1:]) + 1
        ix = ix[(ix >= 5) & (n - ix >= 5)]
        if not len(ix) or h == 0:
            return []
        left = np.cumsum(y)[ix - 1]
        p, q = left / ix, (y.sum() - left) / (n - ix)
        hl, hr = entropy(p), entropy(q)
        gain = h - (ix * hl + (n - ix) * hr) / n
        i = np.argmax(gain)
        j = ix[i]
        kl = 1 + int(0 < p[i] < 1)
        kr = 1 + int(0 < q[i] < 1)
        delta = np.log2(7) - (2 * h - kl * hl[i] - kr * hr[i])
        if gain[i] <= (np.log2(n - 1) + delta) / n:
            return []
        return split(x[:j], y[:j]) + [(x[j - 1] + x[j]) / 2] + split(x[j:], y[j:])

    return split(x, y)


def scale(data, train, num, binary, bins=2, y=None, audit=None):
    cols, names = [], []
    for key, s in data.items():
        tr = s.iloc[train]
        if key in num:
            vals = s.fillna(tr.median()).to_numpy(float)
            if bins == "MDL":
                cuts = mdl(vals[train], y[train])
                reason = "MDL: entropy gain exceeds the coding cost"
            else:
                cuts = np.unique(tr.dropna().quantile(np.arange(1, bins) / bins))
                reason = "Train median" if bins == 2 else "Train tercile"
            if audit is not None:
                for cut in cuts:
                    left = vals[train] <= cut
                    if left.all() or not left.any():
                        continue
                    audit.append(
                        dict(
                            feature=key,
                            cut=cut,
                            reason=reason,
                            left_n=left.sum(),
                            right_n=(~left).sum(),
                            left_positive=y[train][left].mean(),
                            right_positive=y[train][~left].mean(),
                        )
                    )
            ranges = [-np.inf, *cuts, np.inf]
            for lo, hi in zip(ranges[:-1], ranges[1:]):
                cols.append((vals > lo) & (vals <= hi))
                names.append(
                    f"{lo:g} < {key} <= {hi:g}".replace("-inf < ", "").replace(
                        " <= inf", ""
                    )
                )
        elif key in binary:
            cols.append(s.fillna(tr.mode().iloc[0]).to_numpy() == 1)
            names.append(f"{key}=1")
        else:
            vals = s.fillna(tr.mode().iloc[0])
            freq = vals.iloc[train].value_counts()
            rare = set(freq[freq < 5].index)
            for level in sorted(set(freq.index) - rare):
                cols.append(vals.to_numpy() == level)
                names.append(f"{key}={level}")
            if rare:
                cols.append(vals.isin(rare).to_numpy())
                names.append(f"{key}=rare levels")
    x = np.column_stack(cols)
    keep = x[train].any(axis=0) & ~x[train].all(axis=0)
    return x[:, keep].astype(float), [label for label, ok in zip(names, keep) if ok]
