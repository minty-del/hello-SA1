"""Per-class F1 and paired bootstrap on out-of-fold predictions (artifacts/oof_predictions.csv)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score

ART = Path(__file__).resolve().parents[1] / "artifacts"
oof = pd.read_csv(ART / "oof_predictions.csv")
PROP = "PROPOSED: SVD + RBF map + SMOTE + linear SVM"
BASE = ["SVM (tuned)", "Random Forest (tuned)", "XGBoost (tuned)", "Existing: TF-IDF + linear SVM",
        "Existing: TF-IDF + class-weighted linear SVM", "Existing: TF-IDF + SMOTE + linear SVM",
        "Existing: TF-IDF + logistic regression (balanced)", "Ablation: SVD + RBF map + linear SVM (no SMOTE)",
        "Ablation: SVD + SMOTE + linear SVM (no RBF map)", "Neural network: SVD + SMOTE + MLP", PROP]
rows = []
for m in BASE:
    g = oof[oof.model == m].sort_values("idx")
    y, p = g.y.values, g.pred.values
    f1 = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    rec = recall_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    pre = precision_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    rows.append({"model": m, "accuracy_oof": round((y == p).mean(), 4), "macro_f1_oof": round(f1.mean(), 4),
                 "neg_precision": round(pre[0], 3), "neg_recall": round(rec[0], 3), "neg_f1": round(f1[0], 3),
                 "neu_f1": round(f1[1], 3), "pos_f1": round(f1[2], 3),
                 "minority_mean_f1_neg_pos": round((f1[0] + f1[2]) / 2, 4)})
tab = pd.DataFrame(rows)
tab.to_csv(ART / "oof_class_metrics.csv", index=False)
print(tab.to_string(index=False))

# paired bootstrap: proposed minus each baseline, on the 1,800 out-of-fold predictions
rng = np.random.default_rng(42)
P = oof[oof.model == PROP].sort_values("idx")
yp = P.y.values; pp = P.pred.values
boot = []
for b in BASE[:-1]:
    Q = oof[oof.model == b].sort_values("idx")
    pq = Q.pred.values
    diffs = {"macro_f1": [], "neg_recall": [], "accuracy": []}
    for _ in range(2000):
        idx = rng.integers(0, len(yp), len(yp))
        yt = yp[idx]
        a, c = pp[idx], pq[idx]
        diffs["accuracy"].append((a == yt).mean() - (c == yt).mean())
        diffs["macro_f1"].append(f1_score(yt, a, average="macro") - f1_score(yt, c, average="macro"))
        ra = recall_score(yt, a, labels=[0], average=None, zero_division=0)[0]
        rc = recall_score(yt, c, labels=[0], average=None, zero_division=0)[0]
        diffs["neg_recall"].append(ra - rc)
    row = {"baseline": b}
    for k, v in diffs.items():
        v = np.array(v)
        row[f"{k}_diff"] = round(float(np.mean(v)), 4)
        row[f"{k}_ci_low"] = round(float(np.percentile(v, 2.5)), 4)
        row[f"{k}_ci_high"] = round(float(np.percentile(v, 97.5)), 4)
    boot.append(row)
bt = pd.DataFrame(boot)
bt.to_csv(ART / "bootstrap_proposed_vs_baselines.csv", index=False)
print(bt.to_string(index=False))
