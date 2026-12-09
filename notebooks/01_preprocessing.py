# %% [markdown]
# # 01 – Data Inspection and Preprocessing
# **CPCS 433 – Student Dropout and Academic Success Prediction**
# Owner: **Salma Alamoudi** (Pair B)
#
# This notebook prepares the shared dataset used by both models:
# 1. Data inspection (missing values, duplicates, class balance)
# 2. Feature preparation (numerical / binary / nominal features, one-hot encoding)
# 3. Feature–target separation
# 4. Stratified 80/20 train–test split
# 5. Feature scaling (fitted on the training set only)
#
# The prepared data is saved to `data/prepared/` so that the SVM notebook (02) and
# the ANN notebook (03) train and test on exactly the same rows.

# %% [markdown]
# ### Running in Google Colab
# Clone the repository first and move into it (replace the URL with your repo link):
# ```
# !git clone https://github.com/salmaalamoudi2-coder/cpcs433-student-dropout-prediction.git
# %cd cpcs433-student-dropout-prediction/notebooks
# ```

# %%
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA = ROOT / "data"
PREP = DATA / "prepared"
FIG = ROOT / "results" / "figures"
MODELS = ROOT / "results" / "models"
for p in (PREP, FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)
import sys
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import build_preprocessor, NOMINAL, BINARY, NUMERICAL   # shared preprocessing code
print("scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Load and inspect the data
# The file is the original UCI file `data.csv` (semicolon-separated). One column name
# contains a trailing tab character, so column names are stripped.

# %%
df = pd.read_csv(DATA / "data.csv", sep=";", encoding="utf-8-sig")
df.columns = df.columns.str.strip()
print("Shape:", df.shape)
df.head()

# %%
print("Missing values in the whole table:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("Data types:", df.dtypes.value_counts().to_dict())

# %%
counts = df["Target"].value_counts()
share = (counts / len(df) * 100).round(1)
print(pd.DataFrame({"count": counts, "percent": share}))

order = ["Dropout", "Enrolled", "Graduate"]
fig, ax = plt.subplots(figsize=(5, 3.2))
bars = ax.bar(order, counts[order], color=["#c0504d", "#e8a33d", "#4f81bd"])
for b, c in zip(bars, counts[order]):
    ax.text(b.get_x() + b.get_width() / 2, c + 30, f"{c}\n({c / len(df) * 100:.1f}%)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Number of students")
ax.set_ylim(0, counts.max() * 1.25)
ax.set_title("Class distribution of the target")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "class_distribution.png", dpi=300)
plt.show()

# %% [markdown]
# The target is imbalanced: *Graduate* is almost half of the data, while *Enrolled*
# is only about 18%. Because of this, the split is stratified and the models are
# compared with macro-averaged metrics, not only accuracy.

# %% [markdown]
# ## 2. Feature preparation
# Many columns in this dataset are stored as integer **codes** (for example `Course = 9254`).
# These codes are names, not quantities, so they are one-hot encoded. Binary columns are
# kept as 0/1 and true numerical columns are standardised.

# %%
TARGET = "Target"
nominal = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Nacionality", "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]
binary = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International"]
numerical = [c for c in df.columns if c not in nominal + binary + [TARGET]]
assert len(nominal) + len(binary) + len(numerical) == 36
assert (nominal, binary, numerical) == (NOMINAL, BINARY, NUMERICAL)   # same lists as src/preprocessing.py

print(f"{len(numerical)} numerical, {len(binary)} binary, {len(nominal)} nominal features")
print("Distinct codes per nominal feature:")
print(df[nominal].nunique().sort_values(ascending=False).to_string())

# %%
df[numerical].describe().T.round(2)

# %% [markdown]
# ## 3. Feature–target separation
# The target is encoded as **0 = Dropout, 1 = Enrolled, 2 = Graduate**.

# %%
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]
X = df.drop(columns=TARGET)
y = df[TARGET].map({name: i for i, name in enumerate(CLASS_NAMES)})
print(X.shape, y.shape, y.value_counts().sort_index().to_dict())

# %% [markdown]
# ## 4. Stratified 80/20 train–test split
# The test set is put aside now and is never used for fitting, tuning or early stopping.

# %%
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

split_table = pd.DataFrame({
    "train": y_train.value_counts().sort_index(),
    "test": y_test.value_counts().sort_index()}).rename(index=dict(enumerate(CLASS_NAMES)))
split_table.loc["Total"] = split_table.sum()
print(split_table)

# %% [markdown]
# ## 5. Encoding and scaling (fitted on the training set only)
# * Nominal codes → one-hot. Codes that appear in fewer than 1% of training students are
#   merged into one *infrequent* column per feature, which avoids hundreds of almost-empty
#   columns (e.g. 46 occupation codes) and handles codes unseen in training.
# * Numerical features → `StandardScaler` (mean 0, standard deviation 1). Scaling matters
#   for both models: the SVM uses distances and the ANN trains with gradient descent.
# * Binary features → kept as 0/1.
#
# The preprocessor is defined once in `src/preprocessing.py` (`build_preprocessor()`), so the
# same steps can be put inside a `Pipeline` and refitted on each fold during cross-validation.

# %%
preprocessor = build_preprocessor()
preprocessor.fit(X_train_raw)
feature_names = list(preprocessor.get_feature_names_out())

X_train = pd.DataFrame(preprocessor.transform(X_train_raw), columns=feature_names, index=X_train_raw.index)
X_test = pd.DataFrame(preprocessor.transform(X_test_raw), columns=feature_names, index=X_test_raw.index)
n_onehot = len(feature_names) - len(numerical) - len(binary)
print(f"Features after preparation: {len(feature_names)} "
      f"({len(numerical)} scaled numerical + {len(binary)} binary + {n_onehot} one-hot)")
print("Train mean of scaled features (should be ~0):", X_train[numerical].mean().abs().max().round(6))
print("Train std of scaled features (should be ~1):", X_train[numerical].std(ddof=0).mean().round(4))

# %% [markdown]
# ## 6. Save the prepared data
# Both model notebooks load these files, so they use identical training and test rows.

# %%
X_train.to_csv(PREP / "X_train.csv", index=False)
X_test.to_csv(PREP / "X_test.csv", index=False)
y_train.to_csv(PREP / "y_train.csv", index=False)
y_test.to_csv(PREP / "y_test.csv", index=False)
# Raw (unscaled, unencoded) data: for cross-validation with build_preprocessor() inside a Pipeline
X_train_raw.to_csv(PREP / "X_train_raw.csv", index=False)
X_test_raw.to_csv(PREP / "X_test_raw.csv", index=False)      # also used for feature importance in 05
joblib.dump(preprocessor, MODELS / "preprocessor.joblib")

summary = {
    "n_students": int(len(df)), "n_input_features": int(X.shape[1]),
    "missing_values": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
    "class_counts": {k: int(v) for k, v in counts[order].items()},
    "n_train": int(len(y_train)), "n_test": int(len(y_test)),
    "train_class_counts": {CLASS_NAMES[k]: int(v) for k, v in y_train.value_counts().sort_index().items()},
    "test_class_counts": {CLASS_NAMES[k]: int(v) for k, v in y_test.value_counts().sort_index().items()},
    "n_numerical": len(numerical), "n_binary": len(binary), "n_nominal": len(nominal),
    "n_onehot_columns": int(n_onehot), "n_prepared_features": len(feature_names),
}
(ROOT / "results" / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
