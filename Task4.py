from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data import get_splits, load_data
from src.features import add_features

Path("reports").mkdir(exist_ok=True)
df = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = get_splits(df)

fe_tr, fe_va, fe_te = add_features(X_train), add_features(X_val), add_features(X_test)
ord_cols = ["education"]
ohe_cols = ["employment_type", "home_ownership"]
num_cols = [c for c in fe_tr.select_dtypes(include=[np.number]).columns if c not in ord_cols + ohe_cols + ["loan_amount"]]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("ord", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]], handle_unknown="use_encoded_value", unknown_value=-1), ord_cols),
    ("ohe", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
])

X_tr_p = prep.fit_transform(fe_tr)
X_va_p = prep.transform(fe_va)
X_te_p = prep.transform(fe_te)

# 1. Classifier evaluation
clfs = {
    "LogReg": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric="logloss", random_state=42),
}

plt.figure(figsize=(7, 5))
probs_map = {}
for name, clf in clfs.items():
    clf.fit(X_tr_p, y_train)
    probs = clf.predict_proba(X_va_p)[:, 1]
    preds = (probs >= 0.5).astype(int)
    probs_map[name] = probs
    auc = roc_auc_score(y_val, probs)
    print(
        f"{name:<12} Acc={accuracy_score(y_val, preds):.4f} "
        f"P={precision_score(y_val, preds, zero_division=0):.4f} "
        f"R={recall_score(y_val, preds):.4f} "
        f"F1={f1_score(y_val, preds):.4f} AUC={auc:.4f}"
    )
    print(confusion_matrix(y_val, preds))
    if name in {"LogReg", "RandomForest", "XGBoost"}:
        fpr, tpr, _ = roc_curve(y_val, probs)
        plt.plot(fpr, tpr, label=f"{name} ({auc:.3f})")

plt.plot([0, 1], [0, 1], "k--")
plt.legend()
plt.title("ROC Curves (Validation)")
plt.tight_layout()
plt.savefig("reports/task4_roc.png", dpi=150)
plt.close()

# 2. Threshold >= 0.75 recall on validation
prec, rec, thresh = precision_recall_curve(y_val, probs_map["XGBoost"])
valid = np.where(rec[:-1] >= 0.75)[0]
best_i = valid[int(np.argmax(prec[valid]))] if len(valid) else int(np.argmax(rec[:-1]))
chosen_t = float(thresh[best_i])
print(f"Threshold (>=0.75 recall): {chosen_t:.4f} | Precision: {prec[best_i]:.4f} | Recall: {rec[best_i]:.4f}")

# 3. Tuning
rf_gs = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    {"n_estimators": [100, 200], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]},
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
).fit(X_tr_p, y_train)
print("RF best:", rf_gs.best_params_, round(rf_gs.best_score_, 4))

xgb_rs = RandomizedSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5, 6], "learning_rate": [0.02, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0]},
    n_iter=15,
    scoring="roc_auc",
    cv=3,
    random_state=42,
    n_jobs=-1,
).fit(X_tr_p, y_train)
print("XGB best:", xgb_rs.best_params_, round(xgb_rs.best_score_, 4))

# 4. Regression vs mean baseline (without income_to_loan leakage)
reg_num_cols = [c for c in num_cols if c != "income_to_loan"]
reg_prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), reg_num_cols),
    ("ord", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]], handle_unknown="use_encoded_value", unknown_value=-1), ord_cols),
    ("ohe", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
])
X_reg_tr = reg_prep.fit_transform(fe_tr)
X_reg_va = reg_prep.transform(fe_va)

y_reg_tr, y_reg_va = X_train["loan_amount"].to_numpy(), X_val["loan_amount"].to_numpy()
ridge = Ridge(alpha=10.0).fit(X_reg_tr, y_reg_tr)
pred_reg = ridge.predict(X_reg_va)
pred_base = np.full_like(y_reg_va, y_reg_tr.mean(), dtype=float)
print(f"Ridge MAE={mean_absolute_error(y_reg_va, pred_reg):.2f} RMSE={np.sqrt(mean_squared_error(y_reg_va, pred_reg)):.2f} R2={r2_score(y_reg_va, pred_reg):.4f}")
print(f"Base  MAE={mean_absolute_error(y_reg_va, pred_base):.2f} RMSE={np.sqrt(mean_squared_error(y_reg_va, pred_base)):.2f} R2={r2_score(y_reg_va, pred_base):.4f}")

# 5. Single final evaluation on test set
best_clf = xgb_rs.best_estimator_ if xgb_rs.best_score_ >= rf_gs.best_score_ else rf_gs.best_estimator_
test_probs = best_clf.predict_proba(X_te_p)[:, 1]
test_preds = (test_probs >= chosen_t).astype(int)
print(
    f"Final Test -> ROC-AUC={roc_auc_score(y_test, test_probs):.4f} "
    f"F1={f1_score(y_test, test_preds):.4f} "
    f"Recall={recall_score(y_test, test_preds):.4f} "
    f"Precision={precision_score(y_test, test_preds, zero_division=0):.4f}"
)