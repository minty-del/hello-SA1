"""Nested cross-validation experiments on the 1,800-record refined TweetEval subset.

Outer loop : 5-fold stratified CV on the 1,800 records (test folds are never used for tuning).
Inner loop : 3-fold stratified CV grid search on the outer training part, scoring macro-F1.
Models     : tuned SVM, Random Forest and XGBoost (Objective 1); the proposed hybrid framework
             (TF-IDF -> SVD -> RBF Nystroem feature map -> SMOTE -> linear SVM) and existing or
             ablation approaches (Objective 2).

Outputs (artifacts/): grid_results.csv, best_params.csv, fold_metrics.csv, oof_predictions.csv,
                      summary_metrics.csv, ablation summary and bootstrap comparison.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
SEED = 42
NAMES = ["negative", "neutral", "positive"]

data = pd.read_csv(ART / "refined_1800.csv")
X_text = data["text"].values
y = data["label"].values
assert len(data) == 1800

outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


class LinearSVMProba(LinearSVC):
    """Linear SVM (one-vs-rest hinge loss) with softmax-scaled decision scores as probabilities.

    LinearSVC replaces SVC(kernel="linear", probability=True) because the latter runs an internal
    5-fold Platt calibration inside every grid-search fit, which made the search impractical.
    """

    def predict_proba(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        expo = np.exp(scores)
        return expo / expo.sum(axis=1, keepdims=True)


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)


def svd_block():
    return [("tfidf", tfidf()), ("svd", TruncatedSVD(n_components=200, random_state=SEED)),
            ("scale", StandardScaler())]


MODELS = {}

# Objective 1: tuned classical classifiers on TF-IDF features
MODELS["SVM (tuned)"] = (
    Pipeline([("tfidf", tfidf()), ("clf", SVC(probability=True, random_state=SEED))]),
    {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10, 100],
     "clf__class_weight": [None, "balanced"]},
)
MODELS["Random Forest (tuned)"] = (
    Pipeline([("tfidf", tfidf()), ("clf", RandomForestClassifier(n_estimators=300, n_jobs=2,
                                                                  random_state=SEED))]),
    {"clf__max_depth": [None, 30], "clf__min_samples_leaf": [1, 2],
     "clf__class_weight": [None, "balanced_subsample"]},
)
MODELS["XGBoost (tuned)"] = (
    Pipeline([("tfidf", tfidf()), ("clf", XGBClassifier(objective="multi:softprob", n_jobs=2,
                                                         subsample=0.8, colsample_bytree=0.5,
                                                         eval_metric="mlogloss", random_state=SEED))]),
    {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]},
)

# Objective 2: existing and ablation approaches, all tuned with the same inner grid
MODELS["Existing: TF-IDF + linear SVM"] = (
    Pipeline([("tfidf", tfidf()), ("clf", LinearSVMProba(random_state=SEED, max_iter=5000))]),
    {"clf__C": [0.1, 1, 10]},
)
MODELS["Existing: TF-IDF + class-weighted linear SVM"] = (
    Pipeline([("tfidf", tfidf()), ("clf", LinearSVMProba(random_state=SEED, class_weight="balanced", max_iter=5000))]),
    {"clf__C": [0.1, 1, 10]},
)
MODELS["Existing: TF-IDF + SMOTE + linear SVM"] = (
    Pipeline([("tfidf", tfidf()), ("smote", SMOTE(k_neighbors=5, random_state=SEED)),
              ("clf", LinearSVMProba(random_state=SEED, max_iter=5000))]),
    {"clf__C": [0.1, 1, 10]},
)
MODELS["Existing: TF-IDF + logistic regression (balanced)"] = (
    Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    {"clf__C": [0.1, 1, 10]},
)
MODELS["Ablation: SVD + RBF map + linear SVM (no SMOTE)"] = (
    Pipeline(svd_block() + [("rbf", Nystroem(kernel="rbf", random_state=SEED)),
                            ("clf", LinearSVMProba(random_state=SEED, class_weight="balanced", max_iter=5000))]),
    {"rbf__gamma": [0.001, 0.003, 0.01], "rbf__n_components": [300, 600], "clf__C": [0.1, 1, 10]},
)
MODELS["Ablation: SVD + SMOTE + linear SVM (no RBF map)"] = (
    Pipeline(svd_block() + [("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                            ("clf", LinearSVMProba(random_state=SEED, max_iter=5000))]),
    {"clf__C": [0.1, 1, 10]},
)
MODELS["Neural network: SVD + SMOTE + MLP"] = (
    Pipeline(svd_block() + [("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                            ("clf", MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True,
                                                  max_iter=300, random_state=SEED))]),
    {"clf__alpha": [1e-4, 1e-2], "clf__learning_rate_init": [1e-3, 3e-3]},
)
MODELS["PROPOSED: SVD + RBF map + SMOTE + linear SVM"] = (
    Pipeline(svd_block() + [("rbf", Nystroem(kernel="rbf", random_state=SEED)),
                            ("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                            ("clf", LinearSVMProba(random_state=SEED, max_iter=5000))]),
    {"rbf__gamma": [0.001, 0.003, 0.01], "rbf__n_components": [300, 600], "clf__C": [0.1, 1, 10]},
)


def metrics(y_true, y_pred, proba):
    recalls = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "negative_recall": recalls[0],
        "neutral_recall": recalls[1],
        "positive_recall": recalls[2],
        "negative_f1": f1_score(y_true, y_pred, labels=[0], average="macro", zero_division=0),
        "log_loss": log_loss(y_true, proba, labels=[0, 1, 2]),
    }


if __name__ == "__main__":
    grid_rows, best_rows, fold_rows, oof_rows = [], [], [], []
    for name, (pipe, grid) in MODELS.items():
        t0 = time.time()
        oof_proba = np.zeros((len(y), 3))
        oof_pred = np.zeros(len(y), dtype=int)
        for fold, (tr, te) in enumerate(outer.split(X_text, y), start=1):
            search = GridSearchCV(pipe, grid, cv=inner, scoring="f1_macro", refit=True, n_jobs=1)
            search.fit(X_text[tr], y[tr])
            proba = search.predict_proba(X_text[te])
            pred = search.predict(X_text[te])
            oof_proba[te], oof_pred[te] = proba, pred
            m = metrics(y[te], pred, proba)
            fold_rows.append({"model": name, "fold": fold, **m})
            best_rows.append({"model": name, "fold": fold,
                              "best_params": json.dumps(search.best_params_, default=str),
                              "inner_cv_macro_f1": round(search.best_score_, 4)})
            for params, mean, std in zip(search.cv_results_["params"],
                                         search.cv_results_["mean_test_score"],
                                         search.cv_results_["std_test_score"]):
                grid_rows.append({"model": name, "fold": fold, "params": json.dumps(params, default=str),
                                  "inner_cv_macro_f1_mean": round(mean, 4), "std": round(std, 4)})
            print(f"{name} fold {fold}: acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
                  f"negR={m['negative_recall']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        for i in range(len(y)):
            oof_rows.append({"model": name, "idx": i, "y": int(y[i]), "pred": int(oof_pred[i]),
                             "p_neg": oof_proba[i, 0], "p_neu": oof_proba[i, 1], "p_pos": oof_proba[i, 2]})
        pd.DataFrame(grid_rows).to_csv(ART / "grid_results.csv", index=False)
        pd.DataFrame(best_rows).to_csv(ART / "best_params.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(ART / "fold_metrics.csv", index=False)
        pd.DataFrame(oof_rows).to_csv(ART / "oof_predictions.csv", index=False)
        print(f"DONE {name} in {time.time() - t0:.0f}s", flush=True)

    fm = pd.DataFrame(fold_rows)
    summary = fm.groupby("model").agg(["mean", "std"]).drop(columns=["fold"], errors="ignore")
    summary.to_csv(ART / "summary_metrics.csv")
    print("ALL DONE", flush=True)
