# %% [markdown]
# # 03 – Artificial Neural Network / Multi-Layer Perceptron (Pair B)
# **CPCS 433 – Student Dropout and Academic Success Prediction**
# Owner: **Jana Afandi** (Pair B – ANN)
#
# Steps: validation split → class balancing of the training part → training loop with
# early stopping (Adam optimiser, ReLU hidden layers, softmax output) → architecture and
# regularisation search on the validation set → evaluation on the held-out test set
# (accuracy, macro precision/recall/F1, confusion matrix, loss curve).
#
# Run `01_preprocessing.ipynb` first – this notebook loads its prepared data.
# The network is scikit-learn's `MLPClassifier`, so it runs in Colab without a GPU.

# %%
from pathlib import Path
import copy, json, time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss,
                             precision_score, recall_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

RANDOM_STATE = 42
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PREP, FIG, MODELS, RES = (ROOT / "data" / "prepared", ROOT / "results" / "figures",
                          ROOT / "results" / "models", ROOT / "results")

X_train_full = pd.read_csv(PREP / "X_train.csv").to_numpy()
X_test = pd.read_csv(PREP / "X_test.csv").to_numpy()
y_train_full = pd.read_csv(PREP / "y_train.csv").squeeze("columns").to_numpy()
y_test = pd.read_csv(PREP / "y_test.csv").squeeze("columns").to_numpy()
print("Train:", X_train_full.shape, "| Test:", X_test.shape)

# %% [markdown]
# ## 1. Validation split
# 15% of the training set (stratified) is kept as a **validation set**. It is used for early
# stopping and for choosing the architecture. The test set is not touched until the end.

# %%
X_tr, X_val, y_tr, y_val = train_test_split(X_train_full, y_train_full, test_size=0.15,
                                            stratify=y_train_full, random_state=RANDOM_STATE)
print("Training part:", X_tr.shape[0], "| validation:", X_val.shape[0])
print("Training class counts:", dict(zip(CLASS_NAMES, np.bincount(y_tr).tolist())))

# %% [markdown]
# ## 2. Handling class imbalance – random oversampling
# `MLPClassifier` has no `class_weight` option, so the minority classes in the **training part
# only** are randomly duplicated until every class has as many rows as *Graduate*.
# The validation and test sets keep their real class distribution.

# %%
def oversample(X, y, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n_max = np.bincount(y).max()
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_max, replace=True)
                          if (y == c).sum() < n_max else np.where(y == c)[0]
                          for c in np.unique(y)])
    rng.shuffle(idx)
    return X[idx], y[idx]

X_tr_bal, y_tr_bal = oversample(X_tr, y_tr)
print("After oversampling:", dict(zip(CLASS_NAMES, np.bincount(y_tr_bal).tolist())))

# %% [markdown]
# ## 3. Training loop with early stopping
# * Hidden layers use **ReLU**; the output layer uses **softmax** over the three classes and the
#   loss is **cross-entropy**.
# * Optimiser: **Adam**, learning rate 0.001, mini-batches of 64.
# * `alpha` is the L2 penalty (weight decay) that limits overfitting.
# * After every epoch the validation loss is measured. Training stops when it has not improved
#   for 20 epochs (**patience = 20**, maximum 300 epochs) and the weights from the best epoch
#   are restored.

# %%
def train_mlp(hidden, alpha, X, y, lr=1e-3, max_epochs=300, patience=20, seed=RANDOM_STATE):
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                        alpha=alpha, learning_rate_init=lr, batch_size=64, random_state=seed)
    best, best_loss, best_epoch, wait = None, np.inf, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    for epoch in range(1, max_epochs + 1):
        clf.partial_fit(X, y, classes=np.arange(3))
        tl = log_loss(y, clf.predict_proba(X), labels=[0, 1, 2])
        vl = log_loss(y_val, clf.predict_proba(X_val), labels=[0, 1, 2])
        hist["train_loss"].append(tl); hist["val_loss"].append(vl)
        hist["val_macro_f1"].append(f1_score(y_val, clf.predict(X_val), average="macro"))
        if vl < best_loss - 1e-4:
            best, best_loss, best_epoch, wait = copy.deepcopy(clf), vl, epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best, best_epoch, hist

# %% [markdown]
# ## 4. Architecture and regularisation search
# Four architectures (one or two hidden layers) × four L2 strengths = 16 networks, all trained
# on the balanced training part. They are ranked by **macro F1 on the validation set**.

# %%
architectures = [(32,), (64,), (64, 32), (128, 64)]
alphas = [1e-3, 1e-2, 1e-1, 1.0]
rows, runs = [], {}
t0 = time.perf_counter()
for h in architectures:
    for a in alphas:
        m, ep, hist = train_mlp(h, a, X_tr_bal, y_tr_bal)
        pv = m.predict(X_val)
        rows.append({"hidden_layers": str(h), "alpha": a, "best_epoch": ep,
                     "val_loss": min(hist["val_loss"]),
                     "val_accuracy": accuracy_score(y_val, pv),
                     "val_macro_f1": f1_score(y_val, pv, average="macro")})
        runs[(h, a)] = (m, ep, hist)
search_time = time.perf_counter() - t0
search = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
print(f"{len(rows)} networks trained in {search_time:.1f} s")
search.round(4)

# %%
best_row = search.iloc[0]
best_hidden = tuple(int(x) for x in best_row.hidden_layers.strip("()").split(",") if x.strip())
best_alpha = float(best_row.alpha)
print("Selected architecture:", best_hidden, "| alpha:", best_alpha,
      "| stopped at epoch", int(best_row.best_epoch))

# %% [markdown]
# ## 5. Final ANN
# The selected network is retrained (same seed) so the training time can be measured, and the
# weights from the best validation epoch are kept.

# %%
t0 = time.perf_counter()
ann, best_epoch, hist = train_mlp(best_hidden, best_alpha, X_tr_bal, y_tr_bal)
train_time = time.perf_counter() - t0
n_params = sum(w.size for w in ann.coefs_) + sum(b.size for b in ann.intercepts_)
layers = [X_tr.shape[1], *best_hidden, 3]
print("Layers:", " -> ".join(map(str, layers)), f"| trainable parameters: {n_params}")
print(f"Epochs run: {len(hist['val_loss'])} | best epoch: {best_epoch} | training time: {train_time:.2f} s")

t0 = time.perf_counter(); y_pred = ann.predict(X_test); predict_time = time.perf_counter() - t0
proba = ann.predict_proba(X_test)
print(f"Prediction time (885 students): {predict_time:.4f} s")

# %%
fig, ax = plt.subplots(figsize=(5, 3.3))
ep = np.arange(1, len(hist["train_loss"]) + 1)
ax.plot(ep, hist["train_loss"], label="Training loss (balanced)", color="#4f81bd")
ax.plot(ep, hist["val_loss"], label="Validation loss", color="#c0504d")
ax.axvline(best_epoch, ls="--", color="grey", lw=1)
ax.text(best_epoch + 1, max(hist["val_loss"]) * 0.98, f"best epoch = {best_epoch}", fontsize=8, color="grey")
ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
ax.set_title(f"ANN {best_hidden} – loss curve", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "ann_loss_curve.png", dpi=300); plt.show()

# %% [markdown]
# ## 6. Evaluation on the test set

# %%
def evaluate(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, average="macro"),
            "macro_recall": recall_score(y_true, y_pred, average="macro"),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted")}

train_metrics = evaluate(y_train_full, ann.predict(X_train_full))
test_metrics = evaluate(y_test, y_pred)
print(f"Train accuracy: {train_metrics['accuracy']:.4f} | Test accuracy: {test_metrics['accuracy']:.4f}")
print({k: round(v, 4) for k, v in test_metrics.items()})
print()
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

# %%
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Oranges", colorbar=False)
ax.set_title("ANN – confusion matrix (test set)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "ann_confusion_matrix.png", dpi=300); plt.show()
print(cm)

# %% [markdown]
# ## 7. Effect of oversampling
# The selected architecture is trained again **without** oversampling (same split, seed and
# early stopping) to show what balancing changes.

# %%
abl = []
for name, (Xf, yf) in {"no oversampling": (X_tr, y_tr), "random oversampling": (X_tr_bal, y_tr_bal)}.items():
    m, e, _ = train_mlp(best_hidden, best_alpha, Xf, yf)
    p = m.predict(X_test); r = recall_score(y_test, p, average=None)
    pd.DataFrame({"y_true": y_test, "y_pred": p}).to_csv(
        RES / f"ann_{name.replace(' ', '_')}_predictions.csv", index=False)
    abl.append({"training data": name, "best_epoch": e, **{k: evaluate(y_test, p)[k] for k in ["accuracy", "macro_f1"]},
                "recall_Dropout": r[0], "recall_Enrolled": r[1], "recall_Graduate": r[2]})
abl = pd.DataFrame(abl)
abl.round(4)

# %% [markdown]
# ## 8. Save model, predictions and metrics

# %%
joblib.dump(ann, MODELS / "ann.joblib")
pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "p_dropout": proba[:, 0],
              "p_enrolled": proba[:, 1], "p_graduate": proba[:, 2]}).to_csv(
    RES / "ann_predictions.csv", index=False)
report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
out = {"model": "ANN", "hidden_layers": list(best_hidden), "alpha": best_alpha, "learning_rate": 1e-3,
       "batch_size": 64, "patience": 20, "best_epoch": best_epoch, "epochs_run": len(hist["val_loss"]),
       "n_parameters": int(n_params), "n_train_part": int(len(y_tr)), "n_val": int(len(y_val)),
       "n_train_balanced": int(len(y_tr_bal)), "search": search.to_dict("records"),
       "search_time_s": search_time, "train": train_metrics, "test": test_metrics,
       "per_class": {c: report[c] for c in CLASS_NAMES}, "confusion_matrix": cm.tolist(),
       "train_time_s": train_time, "predict_time_s": predict_time,
       "oversampling_ablation": abl.to_dict("records")}
(RES / "ann_metrics.json").write_text(json.dumps(out, indent=2, default=str))
print("Saved results/ann_metrics.json and results/ann_predictions.csv")
