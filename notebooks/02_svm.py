# %% [markdown]
# # 02 – Support Vector Machine (Pair A)
# **CPCS 433 – Student Dropout and Academic Success Prediction**
# Owner: **Lamar Saeedi** (Pair A – SVM)
#
# Steps: baseline SVM → hyperparameter tuning with `GridSearchCV` (kernel, C, gamma,
# class weight) using stratified 5-fold cross-validation → final model → evaluation on
# the held-out test set (accuracy, macro precision/recall/F1, confusion matrix).
#
# Run `01_preprocessing.ipynb` first – this notebook loads its prepared data.

# %%
from pathlib import Path
import json, time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

RANDOM_STATE = 42
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PREP, FIG, MODELS, RES = (ROOT / "data" / "prepared", ROOT / "results" / "figures",
                          ROOT / "results" / "models", ROOT / "results")

X_train = pd.read_csv(PREP / "X_train.csv")
X_test = pd.read_csv(PREP / "X_test.csv")
y_train = pd.read_csv(PREP / "y_train.csv").squeeze("columns")
y_test = pd.read_csv(PREP / "y_test.csv").squeeze("columns")
print("Train:", X_train.shape, "| Test:", X_test.shape)

# %% [markdown]
# ## 1. Baseline SVM (default settings)
# An RBF-kernel SVM with scikit-learn defaults (C = 1, gamma = "scale", no class weights),
# used only as a reference point for the tuned model.

# %%
def evaluate(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, average="macro"),
            "macro_recall": recall_score(y_true, y_pred, average="macro"),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted")}

baseline = SVC(random_state=RANDOM_STATE).fit(X_train, y_train)
baseline_test = evaluate(y_test, baseline.predict(X_test))
print({k: round(v, 4) for k, v in baseline_test.items()})

# %% [markdown]
# ## 2. Hyperparameter tuning with GridSearchCV
# * **Kernel:** linear (straight-line boundary) vs. RBF (curved boundary).
# * **C:** penalty for training errors – small C gives a wider, softer margin; large C fits the
#   training data more closely.
# * **gamma** (RBF only): how far the influence of one training student reaches.
# * **class_weight:** `"balanced"` gives the rare *Enrolled* class a larger penalty weight.
#
# Selection metric: **macro F1**, so all three classes count equally.
# Cross-validation: stratified 5-fold on the training set only.

# %%
param_grid = [
    {"kernel": ["rbf"], "C": [0.1, 1, 10, 100, 1000], "gamma": ["scale", 0.0001, 0.001, 0.01, 0.1],
     "class_weight": [None, "balanced"]},
    {"kernel": ["linear"], "C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(SVC(random_state=RANDOM_STATE), param_grid, scoring="f1_macro",
                    cv=cv, n_jobs=-1, return_train_score=True)
t0 = time.perf_counter()
grid.fit(X_train, y_train)
search_time = time.perf_counter() - t0
n_candidates = len(grid.cv_results_["params"])
print(f"{n_candidates} candidates x 5 folds = {n_candidates * 5} fits in {search_time:.1f} s")
print("Best parameters:", grid.best_params_)
print(f"Best mean CV macro-F1: {grid.best_score_:.4f}")

# %%
cvres = pd.DataFrame(grid.cv_results_)
# scikit-learn stores class_weight=None as NaN; make it readable
cvres["param_class_weight"] = cvres["param_class_weight"].map(lambda v: "balanced" if v == "balanced" else "None")
cvres["param_gamma"] = cvres["param_gamma"].map(lambda v: "-" if pd.isna(v) else str(v))
cols = ["param_kernel", "param_C", "param_gamma", "param_class_weight",
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
top = cvres[cols].sort_values("rank_test_score").head(10)
top.round(4)

# %%
# Best linear vs best RBF configuration (kernel comparison inside the grid)
kernel_best = (cvres.sort_values("mean_test_score", ascending=False)
               .groupby("param_kernel").head(1)[cols])
kernel_best.round(4)

# %%
# Heatmap: CV macro-F1 of the RBF kernel for each (C, gamma), with the best class_weight
best_cw = grid.best_params_["class_weight"]
rbf = cvres[(cvres.param_kernel == "rbf") &
            (cvres.param_class_weight == str(best_cw))].copy()
rbf["gamma"] = rbf.param_gamma.astype(str)
rbf["C"] = rbf.param_C.astype(float)
heat = rbf.pivot_table(index="C", columns="gamma", values="mean_test_score")
heat = heat[["scale", "0.0001", "0.001", "0.01", "0.1"]]
fig, ax = plt.subplots(figsize=(5.2, 3.8))
im = ax.imshow(heat.values, cmap="Blues", vmin=heat.values.min() - 0.02, vmax=heat.values.max())
ax.set_xticks(range(heat.shape[1]), heat.columns)
ax.set_yticks(range(heat.shape[0]), [f"{c:g}" for c in heat.index])
ax.set_xlabel("gamma"); ax.set_ylabel("C")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                color="white" if v > heat.values.mean() + 0.02 else "black")
ax.set_title(f"RBF SVM: 5-fold CV macro-F1\n(class_weight={best_cw})", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIG / "svm_grid_heatmap.png", dpi=300)
plt.show()

# %% [markdown]
# ## 3. Final SVM
# The best configuration is refitted on the whole training set. `probability=True` adds
# Platt-scaled class probabilities, which are used for ROC-AUC in the comparison notebook.

# %%
svm = SVC(**grid.best_params_, probability=True, random_state=RANDOM_STATE)
t0 = time.perf_counter(); svm.fit(X_train, y_train); train_time = time.perf_counter() - t0
t0 = time.perf_counter(); y_pred = svm.predict(X_test); predict_time = time.perf_counter() - t0
proba = svm.predict_proba(X_test)
print(f"Training time: {train_time:.2f} s | prediction time (885 students): {predict_time:.3f} s")
print("Support vectors per class:", dict(zip(CLASS_NAMES, svm.n_support_.tolist())),
      "| total:", int(svm.n_support_.sum()), f"({svm.n_support_.sum() / len(X_train) * 100:.1f}% of training set)")

# %% [markdown]
# ## 4. Evaluation on the test set

# %%
train_metrics = evaluate(y_train, svm.predict(X_train))
test_metrics = evaluate(y_test, y_pred)
print(f"Train accuracy: {train_metrics['accuracy']:.4f} | Test accuracy: {test_metrics['accuracy']:.4f}")
print({k: round(v, 4) for k, v in test_metrics.items()})
print()
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

# %%
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("SVM – confusion matrix (test set)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "svm_confusion_matrix.png", dpi=300)
plt.show()
print(cm)

# %% [markdown]
# ## 5. Effect of class weighting
# Same kernel, C and gamma, trained with and without `class_weight="balanced"`.

# %%
rows = []
for cw in [None, "balanced"]:
    params = {**grid.best_params_, "class_weight": cw}
    m = SVC(**params, random_state=RANDOM_STATE).fit(X_train, y_train)
    p = m.predict(X_test)
    pd.DataFrame({"y_true": y_test, "y_pred": p}).to_csv(
        RES / f"svm_classweight_{str(cw).lower()}_predictions.csv", index=False)
    r = recall_score(y_test, p, average=None)
    rows.append({"class_weight": str(cw), **{k: evaluate(y_test, p)[k] for k in ["accuracy", "macro_f1"]},
                 "recall_Dropout": r[0], "recall_Enrolled": r[1], "recall_Graduate": r[2]})
cw_table = pd.DataFrame(rows)
cw_table.round(4)

# %% [markdown]
# ## 6. Save model, predictions and metrics

# %%
joblib.dump(svm, MODELS / "svm.joblib")
pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "p_dropout": proba[:, 0],
              "p_enrolled": proba[:, 1], "p_graduate": proba[:, 2]}).to_csv(
    RES / "svm_predictions.csv", index=False)
report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
out = {"model": "SVM", "best_params": grid.best_params_, "cv_macro_f1": grid.best_score_,
       "n_candidates": n_candidates, "search_time_s": search_time,
       "baseline_test": baseline_test, "train": train_metrics, "test": test_metrics,
       "per_class": {c: report[c] for c in CLASS_NAMES}, "confusion_matrix": cm.tolist(),
       "train_time_s": train_time, "predict_time_s": predict_time,
       "n_support_vectors": int(svm.n_support_.sum()),
       "kernel_best": kernel_best[["param_kernel", "mean_test_score"]].astype(str).to_dict("records"),
       "class_weight_ablation": cw_table.to_dict("records")}
(RES / "svm_metrics.json").write_text(json.dumps(out, indent=2, default=str))
print("Saved results/svm_metrics.json and results/svm_predictions.csv")
