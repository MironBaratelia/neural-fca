import numpy as np


def explain(net, x, y, test, labels, tree, lr, y_train, n_examples):
    from scipy.special import expit

    logits, h, raw, gate = net.forward(x[test])
    verdict = logits >= 0
    correct = sorted(np.where(verdict == y[test])[0], key=lambda i: test[i])
    errors = sorted(np.where(verdict != y[test])[0], key=lambda i: test[i])
    picks = (correct[:1] + errors[:1])[:n_examples]
    for i in np.argsort(np.abs(logits)):
        if len(picks) == n_examples:
            break
        if i not in picks:
            picks.append(int(i))
    out = net.params[3]
    cs = []
    for j, c in enumerate(net.cs):
        cs.append(
            dict(
                id=j + 1,
                intent=[labels[i] for i in c.intent],
                extent_size=c.extent.bit_count(),
                gate=float(gate[j]),
                purity=sum(
                    int(y_train[b] == 1)
                    for b in range(len(y_train))
                    if (c.extent >> b) & 1
                )
                / c.extent.bit_count(),
                output_weight=float(out[j]),
                parents=[i + 1 for i in net.parents[j]],
                parent_weights={
                    i + 1: float(net.params[1][i, j]) for i in net.parents[j]
                },
                input_weights={
                    labels[i]: float(net.params[0][i, j]) for i in net.inputs[j]
                },
                bias=float(net.params[2][j]),
            )
        )
    objs = []
    for i in picks:
        z = x[test[i] : test[i] + 1]
        contributions = h[i] * out
        assert np.isclose(contributions.sum() + net.params[4][0], logits[i])
        path = []
        node = 0
        while tree.tree_.feature[node] >= 0:
            f = tree.tree_.feature[node]
            yes = z[0, f] > tree.tree_.threshold[node]
            path.append([labels[f], int(yes)])
            node = (tree.tree_.children_right if yes else tree.tree_.children_left)[
                node
            ]
        lc = z[0] * lr.coef_[0]
        assert np.isclose(lc.sum() + lr.intercept_[0], lr.decision_function(z)[0])
        ablate = [
            float(logits[i] - net.forward(z, omit=j)[0][0]) for j in range(len(cs))
        ]
        objs.append(
            dict(
                row=int(test[i]),
                truth=int(y[test[i]]),
                pred=int(verdict[i]),
                probability=float(expit(logits[i])),
                logit=float(logits[i]),
                bias=float(net.params[4][0]),
                active=[labels[j] for j in np.flatnonzero(z)],
                contributions=contributions.tolist(),
                activations=h[i].tolist(),
                raw_activations=raw[i].tolist(),
                ablation=ablate,
                tree_path=path,
                tree_pred=int(tree.predict(z)[0]),
                lr_pred=int(lr.predict(z)[0]),
                lr_bias=float(lr.intercept_[0]),
                lr_logit=float(lr.decision_function(z)[0]),
                lr_contributions={labels[j]: float(lc[j]) for j in np.flatnonzero(lc)},
            )
        )
    return dict(concepts=cs, objects=objs)
