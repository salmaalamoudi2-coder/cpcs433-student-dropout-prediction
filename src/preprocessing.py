"""Shared preprocessing for the CPCS433 dropout project.

Use build_preprocessor() inside a scikit-learn Pipeline so that the encoder and the
scaler are fitted again on the training folds of every cross-validation split
(no data leakage):

    from preprocessing import build_preprocessor
    pipe = Pipeline([("prep", build_preprocessor()), ("model", SVC())])
    GridSearchCV(pipe, {"model__C": [1, 10]}, cv=5).fit(X_train_raw, y_train)

It is the same ColumnTransformer that 01_preprocessing.ipynb fits.
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]   # target codes 0, 1, 2

NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Nacionality", "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]
BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International"]
NUMERICAL = ["Application order", "Previous qualification (grade)", "Admission grade",
             "Age at enrollment",
             "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
             "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
             "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
             "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
             "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
             "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
             "Unemployment rate", "Inflation rate", "GDP"]


def build_preprocessor():
    """Return a new, unfitted preprocessor (19 scaled + 8 binary + one-hot columns)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL),
            ("bin", "passthrough", BINARY),
            ("nom", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                  sparse_output=False), NOMINAL),
        ],
        verbose_feature_names_out=False,
    )
