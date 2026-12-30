import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from common import load, split, build, fit

x, y, g = load(("PatNO", "PatMA"))
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, y, g))
rows = ["| Model | Recall | Precision | ROC AUC |", "|---|---|---|---|"]

for arch in ("cnn", "mobilenet", "efficientnet"):
    prob, pred, scores = np.zeros(len(y)), np.zeros(len(y), int), []
    for train, test in folds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        tr, va = split(train, y, g)
        model = build(arch)
        fit(model, x, y, tr, va)
        fpr, tpr, thr = roc_curve(y[va], model.predict(x[va]).ravel())
        t = min(thr[np.argmax(tpr - fpr)], 0.99)
        prob[test] = model.predict(x[test]).ravel()
        pred[test] = prob[test] >= t
        scores.append((recall_score(y[test], pred[test]),
                       precision_score(y[test], pred[test], zero_division=0),
                       roc_auc_score(y[test], prob[test])))
    m, s = np.mean(scores, axis=0), np.std(scores, axis=0)
    rows.append(f"| {arch} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(m, s)) + " |")
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["normal", "cancer"])
    plt.savefig(f"confusion_{arch}.png")
    plt.close()
    RocCurveDisplay.from_predictions(y, prob)
    plt.savefig(f"roc_{arch}.png")
    plt.close()
    with open("results.md", "w") as f:
        f.write("5-fold patient-level cross-validation (slice metrics)\n\n" + "\n".join(rows) + "\n")
print("\n".join(rows))
