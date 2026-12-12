"""Figures and consolidated result tables for the paper (reads artifacts/, writes figures/ and artifacts/)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART, FIG = ROOT / "artifacts", ROOT / "figures"
FIG.mkdir(exist_ok=True)
SHORT = {
    "SVM (tuned)": "SVM (tuned)",
    "Random Forest (tuned)": "Random Forest (tuned)",
    "XGBoost (tuned)": "XGBoost (tuned)",
    "Existing: TF-IDF + linear SVM": "Linear SVM (TF-IDF)",
    "Existing: TF-IDF + class-weighted linear SVM": "Class-weighted linear SVM",
    "Existing: TF-IDF + SMOTE + linear SVM": "SMOTE + linear SVM",
    "Existing: TF-IDF + logistic regression (balanced)": "Balanced logistic regression",
    "Ablation: SVD + RBF map + linear SVM (no SMOTE)": "RBF map, no SMOTE",
    "Ablation: SVD + SMOTE + linear SVM (no RBF map)": "SMOTE, no RBF map",
    "Neural network: SVD + SMOTE + MLP": "MLP + SMOTE",
    "PROPOSED: SVD + RBF map + SMOTE + linear SVM": "PROPOSED RBF map + SMOTE",
}
fold = pd.read_csv(ART / "fold_metrics.csv")
ext = pd.read_csv(ART / "external_test_metrics.csv")
cv = fold.groupby("model").agg(acc_m=("accuracy", "mean"), acc_s=("accuracy", "std"),
                               f1_m=("macro_f1", "mean"), f1_s=("macro_f1", "std"),
                               loss_m=("log_loss", "mean"), loss_s=("log_loss", "std"),
                               negR_m=("negative_recall", "mean"), negR_s=("negative_recall", "std"),
                               negR_s2=("negative_recall", "std"))
order = list(SHORT.keys())
cv = cv.loc[order]
ext = ext.set_index("model").loc[order]
oof = pd.read_csv(ART / "oof_class_metrics.csv").set_index("model").loc[order]
boot = pd.read_csv(ART / "bootstrap_proposed_vs_baselines.csv")

labels = [SHORT[m] for m in order]
y = np.arange(len(order))
h = 0.38
colors = {"cv": "#4C72B0", "ext": "#DD8452"}

def grouped(ax, a_cv, a_cv_err, a_ext, xlabel, title, xlim=None):
    ax.barh(y - h / 2, a_cv, h, xerr=a_cv_err, color=colors["cv"], label="1,800-record 5-fold CV (mean and SD)", capsize=2)
    ax.barh(y + h / 2, a_ext, h, color=colors["ext"], label="Official TweetEval test (12,272 records)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.tick_params(axis="x", labelsize=8)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", linestyle=":", linewidth=0.6)
    ax.set_axisbelow(True)

# Figure 1: accuracy
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)
grouped(ax, cv.acc_m.values, cv.acc_s.values, ext.accuracy.values, "Accuracy",
        "Accuracy across the two datasets", xlim=(0.0, 0.75))
ax.legend(fontsize=7, loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(FIG / "figure1_accuracy_across_datasets.png", dpi=300)
fig.savefig(FIG / "figure1_accuracy_across_datasets.svg")

# Figure 2: loss (multiclass log loss)
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)
grouped(ax, cv.loss_m.values, cv.loss_s.values, ext.log_loss.values, "Multiclass log loss (lower is better)",
        "Loss across the two datasets", xlim=(0.0, 1.8))
ax.legend(fontsize=7, loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(FIG / "figure2_loss_across_datasets.png", dpi=300)
fig.savefig(FIG / "figure2_loss_across_datasets.svg")

# Consolidated numbers for the paper's tables
res = pd.DataFrame({
    "model": order,
    "cv_accuracy_mean": cv.acc_m.round(3).values, "cv_accuracy_sd": cv.acc_s.round(3).values,
    "cv_macro_f1_mean": cv.f1_m.round(3).values, "cv_macro_f1_sd": cv.f1_s.round(3).values,
    "cv_neg_recall_mean": cv.negR_m.round(3).values, "cv_neg_recall_sd": cv.negR_s.round(3).values,
    "cv_log_loss_mean": cv.loss_m.round(3).values,
    "test_accuracy": ext.accuracy.round(3).values, "test_macro_f1": ext.macro_f1.round(3).values,
    "test_neg_recall": ext.negative_recall.round(3).values, "test_log_loss": ext.log_loss.round(3).values,
    "oof_neg_f1": oof.neg_f1.values, "oof_neu_f1": oof.neu_f1.values, "oof_pos_f1": oof.pos_f1.values,
    "oof_minority_mean_f1": oof.minority_mean_f1_neg_pos.values,
})
res.to_csv(ART / "paper_results_table.csv", index=False)
print(res.to_string(index=False))
print(boot[["baseline", "neg_recall_diff", "neg_recall_ci_low", "neg_recall_ci_high", "macro_f1_diff", "macro_f1_ci_low", "macro_f1_ci_high"]].to_string(index=False))
