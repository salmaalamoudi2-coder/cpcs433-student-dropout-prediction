# %% [markdown]
# # 05 – Model Comparison: SVM vs. ANN
# **CPCS 433 – Student Dropout and Academic Success Prediction**
# Owner: **Salma Alamoudi** (comparison & discussion, with input from both pairs)
#
# Run notebooks 01, 02 and 03 first. Both models were trained and tested on the same
# prepared split, so the comparison is fair. This notebook compares them beyond accuracy:
# macro metrics, per-class results, ROC-AUC, training cost, a significance test,
# error overlap, the effect of class-imbalance handling, and feature importance.
# (Notebook 04 is Joud's optional SVM kernel experiment and is not needed here.)

# %%
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)

RANDOM_STATE = 42
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PREP, FIG, MODELS, RES = (ROOT / "data" / "prepared", ROOT / "results" / "figures",
                          ROOT / "results" / "models", ROOT / "results")

svm_m = json.loads((RES / "svm_metrics.json").read_text())
ann_m = json.loads((RES / "ann_metrics.json").read_text())
svm_p = pd.read_csv(RES / "svm_predictions.csv")
ann_p = pd.read_csv(RES / "ann_predictions.csv")
assert (svm_p.y_true == ann_p.y_true).all(), "Both models must use the same test set"
y_true = svm_p.y_true.to_numpy()
print("Test students:", len(y_true))

# %% [markdown]
# ## 1. Overall comparison on the test set

# %%
def summary(pred, proba=None):
    d = {"Accuracy": accuracy_score(y_true, pred),
         "Balanced accuracy": balanced_accuracy_score(y_true, pred),
         "Macro precision": precision_score(y_true, pred, average="macro"),
         "Macro recall": recall_score(y_true, pred, average="macro"),
         "Macro F1": f1_score(y_true, pred, average="macro"),
         "Weighted F1": f1_score(y_true, pred, average="weighted")}
    if proba is not None:
        d["ROC-AUC (macro, one-vs-rest)"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    return d

pcols = ["p_dropout", "p_enrolled", "p_graduate"]
overall = pd.DataFrame({
    "SVM": summary(svm_p.y_pred, svm_p[pcols].to_numpy()),
    "ANN": summary(ann_p.y_pred, ann_p[pcols].to_numpy())})
overall.loc["Training time (s)"] = [svm_m["train_time_s"], ann_m["train_time_s"]]
overall.loc["Tuning time (s)"] = [svm_m["search_time_s"], ann_m["search_time_s"]]
overall.loc["Prediction time, 885 students (s)"] = [svm_m["predict_time_s"], ann_m["predict_time_s"]]
overall.round(4)

# %% [markdown]
# ## 2. Per-class results

# %%
rows = []
for model, p in [("SVM", svm_p), ("ANN", ann_p)]:
    pr = precision_score(y_true, p.y_pred, average=None)
    rc = recall_score(y_true, p.y_pred, average=None)
    f1 = f1_score(y_true, p.y_pred, average=None)
    for i, c in enumerate(CLASS_NAMES):
        rows.append({"model": model, "class": c, "precision": pr[i], "recall": rc[i], "f1": f1[i]})
per_class = pd.DataFrame(rows)
per_class.pivot(index="class", columns="model", values=["precision", "recall", "f1"]).round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
x = np.arange(3); w = 0.36
for ax, metric in zip(axes, ["recall", "f1"]):
    for k, (model, color) in enumerate([("SVM", "#4f81bd"), ("ANN", "#e8a33d")]):
        v = per_class[per_class.model == model][metric].to_numpy()
        bars = ax.bar(x + (k - 0.5) * w, v, w, label=model, color=color)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, CLASS_NAMES); ax.set_ylim(0, 1.05)
    ax.set_title("Recall per class" if metric == "recall" else "F1-score per class", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "comparison_per_class.png", dpi=300); plt.show()

# %% [markdown]
# ## 3. Confusion matrices (row-normalised: % of each true class)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, (model, p, cmap) in zip(axes, [("SVM", svm_p, "Blues"), ("ANN", ann_p, "Oranges")]):
    cm = confusion_matrix(y_true, p.y_pred)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j] * 100:.0f}%)", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(3), CLASS_NAMES, fontsize=8); ax.set_yticks(range(3), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(model, fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "comparison_confusion_matrices.png", dpi=300); plt.show()

# %% [markdown]
# ## 4. Is the difference significant? McNemar's exact test
# Only the students that **one model gets right and the other gets wrong** matter for this test.

# %%
svm_ok = svm_p.y_pred.to_numpy() == y_true
ann_ok = ann_p.y_pred.to_numpy() == y_true
both_ok, both_wrong = int((svm_ok & ann_ok).sum()), int((~svm_ok & ~ann_ok).sum())
only_svm, only_ann = int((svm_ok & ~ann_ok).sum()), int((~svm_ok & ann_ok).sum())
mcnemar_p = binomtest(only_svm, only_svm + only_ann, 0.5).pvalue
agreement = float((svm_p.y_pred == ann_p.y_pred).mean())
print(f"Both correct: {both_ok} | both wrong: {both_wrong} | only SVM correct: {only_svm} | only ANN correct: {only_ann}")
print(f"McNemar exact p-value (accuracy): {mcnemar_p:.4f}")
print(f"The two models give the same prediction for {agreement * 100:.1f}% of test students")

# %%
# Which true classes are the shared errors in?
shared = pd.Series(np.array(CLASS_NAMES)[y_true[~svm_ok & ~ann_ok]]).value_counts()
print("Students both models misclassify, by true class:")
print(shared.to_string())
enr = y_true == 1
print(f"\nEnrolled students misclassified by both models: {int((~svm_ok & ~ann_ok & enr).sum())} of {int(enr.sum())}")

# %% [markdown]
# ## 5. Same imbalance handling for both models
# Each pair made its own choice: the SVM grid search picked `class_weight=None`, while the ANN
# was trained on an oversampled training set. To separate the effect of the **model** from the
# effect of **imbalance handling**, both models are shown under both settings
# (predictions saved by notebooks 02 and 03).

# %%
variants = {
    ("SVM", "No imbalance handling"): "svm_classweight_none_predictions.csv",
    ("SVM", "With imbalance handling"): "svm_classweight_balanced_predictions.csv",
    ("ANN", "No imbalance handling"): "ann_no_oversampling_predictions.csv",
    ("ANN", "With imbalance handling"): "ann_random_oversampling_predictions.csv",
}
rows = []
for (model, setting), f in variants.items():
    p = pd.read_csv(RES / f)
    r = recall_score(p.y_true, p.y_pred, average=None)
    rows.append({"model": model, "setting": setting,
                 "accuracy": accuracy_score(p.y_true, p.y_pred),
                 "macro_f1": f1_score(p.y_true, p.y_pred, average="macro"),
                 "recall_Dropout": r[0], "recall_Enrolled": r[1], "recall_Graduate": r[2]})
matched = pd.DataFrame(rows)
matched.round(4)

# %% [markdown]
# ## 6. Which features matter? Permutation importance
# Each original feature (before one-hot encoding) is shuffled in the test set and the drop in
# macro F1 is measured (10 repeats). A large drop means the model relies on that feature.

# %%
X_test_raw = pd.read_csv(PREP / "X_test_raw.csv")
pre = joblib.load(MODELS / "preprocessor.joblib")
svm_model, ann_model = joblib.load(MODELS / "svm.joblib"), joblib.load(MODELS / "ann.joblib")
names = list(pre.get_feature_names_out())
to_frame = FunctionTransformer(lambda a: pd.DataFrame(a, columns=names))   # SVM was fitted on a DataFrame
pipes = {"SVM": make_pipeline(pre, to_frame, svm_model), "ANN": make_pipeline(pre, ann_model)}

imp = {}
for model, pipe in pipes.items():
    r = permutation_importance(pipe, X_test_raw, y_true, scoring="f1_macro", n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=-1)
    imp[model] = pd.Series(r.importances_mean, index=X_test_raw.columns)
imp = pd.DataFrame(imp).sort_values("SVM", ascending=False)
imp["rank_SVM"] = imp.SVM.rank(ascending=False).astype(int)
imp["rank_ANN"] = imp.ANN.rank(ascending=False).astype(int)
imp.head(10).round(4)

# %%
top = imp.assign(mean=imp[["SVM", "ANN"]].mean(axis=1)).sort_values("mean", ascending=False).head(8)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
yy = np.arange(len(top))[::-1]
ax.barh(yy + 0.2, top.SVM, 0.4, label="SVM", color="#4f81bd")
ax.barh(yy - 0.2, top.ANN, 0.4, label="ANN", color="#e8a33d")
ax.set_yticks(yy, [s.replace("Curricular units", "CU") for s in top.index], fontsize=8)
ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Permutation importance (test set)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", dpi=300); plt.show()

# %% [markdown]
# ## 7. Save the comparison summary

# %%
out = {"overall": overall.to_dict(), "per_class": per_class.to_dict("records"),
       "mcnemar": {"both_correct": both_ok, "both_wrong": both_wrong, "only_svm_correct": only_svm,
                   "only_ann_correct": only_ann, "p_value": mcnemar_p, "agreement": agreement},
       "shared_errors_by_class": shared.to_dict(), "matched_imbalance": matched.to_dict("records"),
       "permutation_importance": imp[["SVM", "ANN"]].to_dict()}
(RES / "comparison_summary.json").write_text(json.dumps(out, indent=2, default=float))
print("Saved results/comparison_summary.json")
