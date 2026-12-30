# Week 2 Weekly Assessment — Summary Report

## 1. Task 1: Concepts, Splits & Leakage

### Problem Classification
* **Spam detection:** Supervised (binary classification)
* **Customer segmentation:** Unsupervised (clustering)
* **House price prediction:** Supervised (regression)
* **Anomaly detection:** Unsupervised by default (or semi-supervised when trained only on normal records; supervised if labeled anomalies are available)

### 7-Step ML Workflow
1. Define the business target, constraints, and evaluation metrics.
2. Split data into train/validation/test (60/20/20 stratified; hold out test first) before fitting transformers.
3. Audit data and engineer domain features inside leak-free pipelines.
4. Train baseline and candidate models using cross-validation.
5. Tune hyperparameters and choose a decision threshold on validation/OOF predictions.
6. Run one held-out test evaluation and inspect errors/trade-offs.
7. Package artifacts, run inference, and monitor drift.

### Data Leakage Note
Scaling before splitting leaks validation and test mean/variance into the scaler parameters, making validation accuracy look artificially optimistic. Fitting `StandardScaler` strictly on the training fold and transforming validation/test data reflects real unseen applicants. Always place imputers and scalers inside `Pipeline` / `ColumnTransformer` objects during CV.

---

## 2. Task 3: Model Validation & K-Means Segmentation

### Model Validation Table (Validation ROC-AUC)
| Model | Validation Score (ROC-AUC) | Notes |
| --- | --- | --- |
| LogisticRegression | *(paste printed value)* | Baseline linear classifier inside pipeline |
| DecisionTree | *(paste printed value)* | Depth-capped tree (`max_depth=5`) |
| RandomForest | *(paste printed value)* | OOB score printed in Task 3 |
| XGBoost | *(paste printed value)* | Early stopping on validation set |

### K-Means Customer Segments
Refer to `reports/task3_kmeans.png` for the elbow (inertia) and silhouette curves across `k = 2..8`. Replace the bracketed notes below with your printed `df_seg.groupby("cluster")` means:
* **Cluster 0:** *(e.g., moderate income, balanced loan size, mid credit score)*
* **Cluster 1:** *(e.g., higher income, lower relative loan burden)*
* **Cluster 2:** *(e.g., lower credit score / higher default rate)*
* **Cluster 3:** *(e.g., large loan amounts relative to income)*

---

## 3. Task 4: Thresholding, Regression Baseline & Final Test

### Decision Threshold Trade-Off
* **Selected threshold:** `0.1518` (chosen on validation to achieve `>= 0.75` recall)
* **Validation precision at threshold:** `0.2753`
* **Test recall at threshold:** `0.9143`
* **Why accuracy misleads on imbalanced data:** Predicting the majority non-default class can yield high accuracy while missing most actual defaults (near-zero recall).

### Regression vs. Mean Baseline (`loan_amount`)
| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Ridge (`alpha=10.0`) | 6426.81 | 9941.37 | 0.9036 |
| Mean Baseline | 22514.08 | 32027.08 | -0.0006 |

### Final Single-Shot Test Metrics (Selected Tuned Model)
* **Model selected**: Tuned XGBoost (`RandomizedSearchCV` winner)
* **ROC-AUC**: `0.6109`
* **F1**: `0.3556`
* **Recall**: `0.9143`
* **Precision**: `0.2207`