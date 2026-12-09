# %% [markdown]
# # 04 – SVM Kernel Comparison (Pair A)
# **CPCS 433 – Student Dropout and Academic Success Prediction**
# Owner: **Joud Hakami** (Pair A – SVM)
#
# Three SVM kernels (Linear, RBF and Polynomial) are compared to find the most suitable
# kernel. `GridSearchCV` tunes each kernel with stratified five-fold cross-validation on the
# training set. The preprocessing is placed **inside the pipeline**, so the encoder and the
# scaler are fitted again on the training folds of every split (no data leakage).
#
# Run `01_preprocessing.ipynb` first – this notebook loads the raw training split it saved.
# Original Colab notebook: https://colab.research.google.com/drive/1v3hEEXEDyXprrLEdRfJul1ZoHEYQObks

# %%
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

RANDOM_STATE = 42
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import build_preprocessor   # same preprocessing steps as notebook 01

PREP, FIG, RES = ROOT / "data" / "prepared", ROOT / "results" / "figures", ROOT / "results"
X_train = pd.read_csv(PREP / "X_train_raw.csv")       # before encoding and scaling
y_train = pd.read_csv(PREP / "y_train.csv").squeeze("columns")
print("Training set:", X_train.shape)

# %% [markdown]
# ## 1. Search space
# * **C:** 0.1, 1, 10 for all three kernels
# * **gamma:** "scale", 0.01, 0.1 for the RBF and Polynomial kernels
# * **degree:** 2 and 3 for the Polynomial kernel
#
# Metrics: accuracy, macro precision, macro recall and macro F1. The best setting of each
# kernel is chosen by **macro F1**, which gives the three classes equal weight.

# %%
grids = {
    "linear": {"svm__C": [0.1, 1, 10]},
    "rbf": {"svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1]},
    "poly": {"svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1], "svm__degree": [2, 3]},
}
scoring = {"accuracy": "accuracy", "precision": "precision_macro",
           "recall": "recall_macro", "f1": "f1_macro"}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# %% [markdown]
# ## 2. Grid search for each kernel

# %%
rows, best_params = [], {}
for kernel, grid in grids.items():
    pipe = Pipeline([("prep", build_preprocessor()), ("svm", SVC(kernel=kernel, random_state=RANDOM_STATE))])
    search = GridSearchCV(pipe, grid, scoring=scoring, refit="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    i, r = search.best_index_, search.cv_results_
    best_params[kernel] = {k.replace("svm__", ""): v for k, v in search.best_params_.items()}
    rows.append({"Kernel": kernel, **{m: r[f"mean_test_{m}"][i] * 100 for m in scoring}})
    print(f"{kernel:7s} best parameters: {best_params[kernel]}")

results = pd.DataFrame(rows).set_index("Kernel")
results.columns = ["Accuracy", "Precision", "Recall", "F1-score"]
results.round(2)

# %% [markdown]
# ## 3. Kernel comparison chart

# %%
ax = results.plot(kind="bar", figsize=(10, 6), width=0.75, rot=0,
                  color=["#1f3f5f", "#8fb4c7", "#6f8c96", "#9aaabd"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.set_ylim(0, 100); ax.set_ylabel("Performance (%)"); ax.set_xlabel("SVM Kernel")
ax.set_title("SVM Kernel Performance Comparison"); ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(FIG / "svm_kernel_comparison_notebook.png", dpi=300); plt.show()

# %% [markdown]
# ## 4. Selected kernel

# %%
best_kernel = results["F1-score"].idxmax()
print(f"Selected kernel: {best_kernel} (mean CV macro F1 = {results.loc[best_kernel, 'F1-score']:.2f}%)")
print("Best parameters:", best_params[best_kernel])
_ = (RES / "svm_kernel_comparison.json").write_text(json.dumps(
    {"results_percent": results.round(4).to_dict("index"), "best_params": best_params,
     "selected_kernel": best_kernel}, indent=2, default=str))

# %% [markdown]
# The differences between the kernels are small, but RBF has the highest mean cross-validation
# macro F1-score, so the RBF kernel is used for the SVM. Notebook 02 then tunes the RBF kernel
# with a wider grid (larger C, smaller gamma) to select the final SVM.
