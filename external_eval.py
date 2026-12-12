"""Train each model on the full 1,800-record subset and score on the official TweetEval test split.

Hyperparameters are the modal values selected in the nested cross-validation (best_params.csv).
Output: artifacts/external_test_metrics.csv, artifacts/external_test_class_metrics.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402  (reuses the exact pipelines and metric code)
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import recall_score, f1_score  # noqa: E402

warnings.filterwarnings("ignore")
ART = rx.ART
test = pd.read_csv(ART / "official_test_refined.csv")
Xtr, ytr = rx.X_text, rx.y
Xte, yte = test["text"].values, test["label"].values
bp = pd.read_csv(ART / "best_params.csv")


def modal_params(model: str) -> dict:
    vals = bp[bp.model == model].best_params.map(json.loads)
    keys = vals.iloc[0].keys()
    out = {}
    for k in keys:
        counts = pd.Series([json.dumps(v[k]) for v in vals]).value_counts()
        out[k] = json.loads(counts.index[0])
    return out


rows, cls_rows = [], []
for name, (pipe, _grid) in rx.MODELS.items():
    est = clone(pipe).set_params(**modal_params(name))
    est.fit(Xtr, ytr)
    proba = est.predict_proba(Xte)
    pred = est.predict(Xte)
    m = rx.metrics(yte, pred, proba)
    rows.append({"model": name, **{k: round(float(v), 4) for k, v in m.items()},
                 "params": json.dumps(modal_params(name))})
    rec = recall_score(yte, pred, average=None, labels=[0, 1, 2], zero_division=0)
    f1 = f1_score(yte, pred, average=None, labels=[0, 1, 2], zero_division=0)
    cls_rows.append({"model": name, "neg_f1": round(f1[0], 4), "neu_f1": round(f1[1], 4),
                     "pos_f1": round(f1[2], 4), "neg_recall": round(rec[0], 4),
                     "minority_mean_f1_neg_pos": round((f1[0] + f1[2]) / 2, 4)})
    print(f"{name}: acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} negR={rec[0]:.3f} logloss={m['log_loss']:.3f}",
          flush=True)

pd.DataFrame(rows).to_csv(ART / "external_test_metrics.csv", index=False)
pd.DataFrame(cls_rows).to_csv(ART / "external_test_class_metrics.csv", index=False)
print("saved")
