from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, prob):
    pred = prob >= 0.5
    return dict(
        f1=f1_score(y, pred, zero_division=0),
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        auc=roc_auc_score(y, prob),
        confusion=confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist(),
    )
