# Adult Census Income Classification – Machine Learning Assignment

Comparison of five classification models (Logistic Regression, Decision Tree, kNN, Gaussian Naive Bayes and Random Forest) on the UCI **Adult Census Income** dataset.

---

## 1. Problem Statement

Predict whether a person earns **more than USD 50,000 per year** (`>50K`) or **at most USD 50,000** (`<=50K`) from demographic and employment attributes taken from the 1994 US Census.
This is a **binary classification** problem. Five different classifiers are trained on the same, identically pre-processed data and compared using Accuracy, AUC, Precision, Recall, F1-score and Matthews Correlation Coefficient (MCC).

---

## 2. Dataset Description

| Item | Details |
|---|---|
| Source | UCI Machine Learning Repository – *Adult* (Census Income) dataset: https://archive.ics.uci.edu/dataset/2/adult (same data on OpenML: `adult`, version 2) |
| Instances | 48,842 (before duplicate removal) |
| Features | 14 (6 numerical + 8 categorical) |
| Target variable | `income` → `>50K` (positive class, 1) / `<=50K` (negative class, 0) |
| Missing values | `workclass`, `occupation`, `native-country` (recorded as `?` in the raw file) |
| Duplicates | Present – removed before the train/test split |

**Why this dataset:** This dataset is selected because it meets every requirement of the assignment (14 features against a minimum of 12 and 48,842 instances against a minimum of 1,000), has a realistic mix of numerical and categorical features, contains genuine missing values (6,465 cells) and duplicate rows (52) that must be handled, and has an imbalanced target (76.07 % vs 23.93 %), which makes AUC, F1 and MCC meaningful in addition to accuracy.

**Feature types**

* Numerical (6): `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`
* Categorical (8): `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`

**Class distribution** (full dataset, before duplicate removal)

| Class | Count | Percentage |
|---|---|---|
| `<=50K` | 37,155 | 76.07 % |
| `>50K` | 11,687 | 23.93 % |

The classes are imbalanced (imbalance ratio ≈ 3.18 : 1). A majority-class classifier would already score about 76 % accuracy, so accuracy alone is misleading. A stratified split keeps the same class ratio in train and test (23.94 % positive in both).

![Class distribution](results/class_distribution.png)

**Missing values and duplicates found**

| Column | Missing values |
|---|---|
| `workclass` | 2,799 |
| `occupation` | 2,809 |
| `native-country` | 857 |
| **Total missing cells** | **6,465** |

52 exact duplicate rows were removed, leaving 48,790 rows (39,032 train / 9,758 test). After one-hot encoding the 14 features become 105 model inputs.

---

## 3. GitHub Repository Link

🔗 **https://github.com/Sudipta013/BITS_ML_Assignment**

---

## 4. Data Pre-processing

| Step | What was done |
|---|---|
| Cleaning | Whitespace stripped, `?` converted to `NaN`, target labels normalised |
| Missing values | Numerical → median imputation; categorical → most-frequent (mode) imputation |
| Duplicates | Exact duplicate rows detected and dropped **before** splitting (prevents the same row from being in both train and test) |
| Encoding | One-Hot Encoding for categorical features (`handle_unknown="ignore"`) |
| Scaling | `StandardScaler` on numerical features (needed for Logistic Regression and kNN; harmless for the others) |
| Split | 80 : 20 train/test, **stratified** on the target, `random_state = 42` |
| Leakage control | All imputers/encoders/scalers live inside a scikit-learn `Pipeline`, so they are **fitted on the training data only** and merely applied to the test data |

---

## 5. Models Used

All five models are trained on the same training split and evaluated on the same test split.

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, `random_state=42` (L2 penalty, default C=1.0) |
| Decision Tree | `max_depth=8`, `min_samples_leaf=10`, `random_state=42` |
| kNN | `n_neighbors=15`, `weights="distance"` |
| Naive Bayes | `GaussianNB()` (default smoothing) |
| Random Forest (Ensemble) | `n_estimators=200`, `min_samples_leaf=2`, `random_state=42` |

### Comparison table

Evaluation on the 20 % hold-out test set (9,758 rows):

| **ML Model Name** | **Accuracy** | **AUC** | **Precision** | **Recall** | **F1** | **MCC** |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | 0.8477 | 0.9020 | 0.7258 | 0.5848 | 0.6477 | 0.5572 |
| **Decision Tree** | 0.8514 | 0.9018 | 0.7561 | 0.5599 | 0.6434 | 0.5621 |
| **kNN** | 0.8350 | 0.8842 | 0.6745 | 0.6006 | 0.6354 | 0.5307 |
| **Naive Bayes** | 0.6173 | 0.8329 | 0.3777 | 0.9242 | 0.5363 | 0.3855 |
| **Random Forest (Ensemble)** | **0.8636** | **0.9158** | **0.7700** | 0.6134 | **0.6829** | **0.6037** |

Confusion-matrix counts (positive class = `>50K`):

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Logistic Regression | 6906 | 516 | 970 | 1366 |
| Decision Tree | 7000 | 422 | 1028 | 1308 |
| kNN | 6745 | 677 | 933 | 1403 |
| Naive Bayes | 3865 | 3557 | 177 | 2159 |
| Random Forest (Ensemble) | 6994 | 428 | 903 | 1433 |

### Visualisation of the metrics

**All metrics for all models**

![All metrics for all models](results/metrics_comparison_grouped.png)

**Each metric separately**

![Each metric separately](results/metrics_comparison_individual.png)

**Confusion matrices**

![Confusion matrices](results/confusion_matrices.png)

---

## 6. Observations on Model Performance

| **ML Model Name** | **Observation about model performance** |
| --- | --- |
| **Logistic Regression** | Accuracy 84.77 %, AUC 0.902, MCC 0.557. Good baseline, but it misses 970 of the 2,336 high earners (recall 58.5 %). |
| **Decision Tree** | Accuracy 85.14 %, AUC 0.902, MCC 0.562. Slightly better than Logistic Regression and has the fewest false positives (422), but the lowest recall (56.0 %). |
| **kNN** | Accuracy 83.50 %, AUC 0.884, MCC 0.531. Lowest scores among the four stronger models; recall is 60.1 % but it makes 677 false positives. |
| **Naive Bayes** | Accuracy 61.73 %, AUC 0.833, MCC 0.386. Worst model: recall is very high (92.4 %) but precision is only 37.8 % because it wrongly predicts `>50K` for 3,557 people. |
| **Random Forest (Ensemble)** | Accuracy 86.36 %, AUC 0.916, MCC 0.604. Best accuracy, AUC, precision (77.0 %), F1 (0.683) and MCC, with only 428 false positives. |
| **Overall Winner for the dataset is** | **Random Forest (Ensemble)** – best on 5 of 6 metrics, with MCC 0.604 against 0.562 for the next best model (Decision Tree). |

---

## 7. Screenshots of execution in BITS LAB
![prayogshala screenshot 1](results/prayogshala1.png)
![prayogshala screenshot 2](results/prayogshala2.png)
![prayogshala screenshot](results/prayogshala.png)

