# Student Dropout and Academic Success Prediction — SVM vs. ANN

CPCS 433 – Artificial Intelligence Topics (Machine Learning), course project, Fall 2026
Team: Joud Hakami · Lamar Saeedi · Jana Afandi · Salma Alamoudi

We predict whether a student will **drop out**, **stay enrolled**, or **graduate**, using the UCI
*Predict Students' Dropout and Academic Success* dataset (4,424 students, 36 features, 3 classes).
We compare two models on the same split:

* **Pair A (Joud & Lamar):** Support Vector Machine (SVM)
* **Pair B (Salma & Jana):** Artificial Neural Network (multi-layer perceptron, ANN)

## Results (held-out test set, 885 students)

| Metric | SVM | ANN |
|---|---|---|
| Accuracy | 0.763 | 0.745 |
| Macro F1 | 0.690 | 0.702 |
| Balanced accuracy | 0.682 | 0.710 |
| Recall – Enrolled | 0.403 | 0.604 |
| ROC-AUC (macro, OvR) | 0.884 | 0.879 |

The SVM is more accurate overall, while the ANN (trained on an oversampled training set) finds far
more *Enrolled* students. McNemar's test finds no significant accuracy difference (p = 0.14).
Full details are in `05_comparison.ipynb`.

## Repository layout

```
data/
  data.csv                  original UCI file (semicolon-separated)
  prepared/                 output of notebook 01 (shared by both models):
                            X_train_raw / X_test_raw  = before encoding and scaling
                            X_train / X_test          = encoded and scaled (106 columns)
                            y_train / y_test          = labels (0 Dropout, 1 Enrolled, 2 Graduate)
src/
  preprocessing.py          build_preprocessor(): the shared encoding + scaling steps,
                            to use inside a Pipeline during cross-validation
notebooks/
  01_preprocessing.ipynb    Salma – inspection, encoding, stratified 80/20 split, scaling
  02_svm.ipynb              Lamar – SVM, GridSearchCV (kernel, C, gamma, class weight), evaluation
  03_ann.ipynb              Jana  – ANN, oversampling, early stopping, architecture search, evaluation
  04_svm_kernel_comparison.ipynb  Joud – linear vs RBF vs polynomial kernel comparison
                            (original Colab: https://colab.research.google.com/drive/1v3hEEXEDyXprrLEdRfJul1ZoHEYQObks)
  05_comparison.ipynb       Salma – SVM vs. ANN comparison, significance test, feature importance
  *.py                      the same notebooks as plain scripts (jupytext percent format)
results/
  figures/                  all figures used in the paper and slides
  models/                   saved preprocessor and trained models (joblib)
  *_metrics.json, *_predictions.csv, comparison_summary.json
```

## How to reproduce

**Locally**

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_svm.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_ann.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_svm_kernel_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_comparison.ipynb
```

**Google Colab** – in the first cell of each notebook run:

```
!git clone https://github.com/salmaalamoudi2-coder/cpcs433-student-dropout-prediction.git
%cd cpcs433-student-dropout-prediction/notebooks
```

then *Runtime → Run all*. Run the notebooks in order 01 → 02 → 03 → 04 → 05. No GPU is needed.
In Colab each notebook gets its own runtime. Because `data/prepared/` and `results/` are
committed to this repository, every notebook can also be run on its own after cloning.

All randomness uses `random_state = 42`, so the metrics should match the paper. Timing values
(training/prediction seconds) depend on the machine and will differ slightly.

## Pipeline summary

1. **Preprocessing (01):** no missing values or duplicates; 9 nominal code features one-hot
   encoded (codes under 1% of training rows grouped), 8 binary features kept as 0/1, 19 numerical
   features standardised → 106 inputs. Stratified 80/20 split (3,539 / 885). Encoders and scaler
   are fitted on the training set only.
2. **SVM (02):** 58 configurations (RBF: C ∈ {0.1, 1, 10, 100, 1000}, γ ∈ {scale, 1e-4, 1e-3, 1e-2,
   1e-1}; linear: C ∈ {0.01, 0.1, 1, 10}; each with and without balanced class weights), stratified
   5-fold CV, macro-F1. Best: RBF, C = 100, γ = 0.001, no class weights.
3. **ANN (03):** 15% validation split; training part randomly oversampled; ReLU hidden layers,
   softmax output, Adam (lr 0.001, batch 64), L2 penalty, early stopping (patience 20).
   16 networks searched; best: one hidden layer of 32 neurons, α = 0.1.
4. **Kernel comparison (04, Joud):** linear, RBF and polynomial SVMs compared with GridSearchCV
   (preprocessing inside the pipeline, stratified 5-fold CV). Best: RBF (CV macro F1 70.77%).
5. **Comparison (05):** macro metrics, per-class results, ROC-AUC, timing, McNemar's test, error
   overlap, matched imbalance handling, permutation feature importance.

## Dataset

V. Realinho, J. Machado, L. Baptista, and M. V. Martins, "Predicting student dropout and academic
success," *Data*, vol. 7, no. 11, Art. no. 146, 2022, doi: 10.3390/data7110146.
UCI Machine Learning Repository, dataset 697 (CC BY 4.0):
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
