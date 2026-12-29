from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data import get_splits, load_data
from src.features import add_features

Path("reports").mkdir(exist_ok=True)
df = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = get_splits(df)

fe_tr = add_features(X_train)
fe_va = add_features(X_val)

ord_cols = ["education"]
ohe_cols = ["employment_type", "home_ownership"]
num_cols = [c for c in fe_tr.select_dtypes(include=[np.number]).columns if c not in ord_cols + ohe_cols + ["loan_amount"]]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("ord", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]], handle_unknown="use_encoded_value", unknown_value=-1), ord_cols),
    ("ohe", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
])

# 1. Classifiers
pipes = {
    "LogisticRegression": Pipeline([("fe", FunctionTransformer(add_features, validate=False)), ("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
    "DecisionTree": Pipeline([("fe", FunctionTransformer(add_features, validate=False)), ("prep", prep), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))]),
    "RandomForest": Pipeline([("fe", FunctionTransformer(add_features, validate=False)), ("prep", prep), ("clf", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=-1))]),
}

rows = []
for name, p in pipes.items():
    p.fit(X_train, y_train)
    auc = roc_auc_score(y_val, p.predict_proba(X_val)[:, 1])
    rows.append({"Model": name, "Validation score": round(auc, 4)})
    if name == "RandomForest":
        print(f"RF OOB score: {p.named_steps['clf'].oob_score_:.4f}")

X_tr_p = prep.fit_transform(fe_tr)
X_va_p = prep.transform(fe_va)
xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, eval_metric="logloss", early_stopping_rounds=20, random_state=42)
xgb.fit(X_tr_p, y_train, eval_set=[(X_va_p, y_val)], verbose=False)
rows.append({"Model": "XGBoost", "Validation score": round(roc_auc_score(y_val, xgb.predict_proba(X_va_p)[:, 1]), 4)})

print("\nModel | Validation score")
print(pd.DataFrame(rows).to_string(index=False))

# 2. 5-row probability vs prediction comparison
lr = pipes["LogisticRegression"]
print("\n5-row LR probs vs preds:")
print(pd.DataFrame({"prob": lr.predict_proba(X_val.iloc[:5])[:, 1].round(4), "pred": lr.predict(X_val.iloc[:5])}))

# 3. Top 5 feature importances
names = prep.get_feature_names_out()
print("\nTop 5 RF:", pd.Series(pipes["RandomForest"].named_steps["clf"].feature_importances_, index=names).nlargest(5).to_dict())
print("Top 5 XGB:", pd.Series(xgb.feature_importances_, index=names).nlargest(5).to_dict())

# 4. Regression without target/ratio leakage (exclude loan_amount and income_to_loan)
reg_num_cols = [c for c in num_cols if c != "income_to_loan"]
reg_prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), reg_num_cols),
    ("ord", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]], handle_unknown="use_encoded_value", unknown_value=-1), ord_cols),
    ("ohe", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
])
X_reg_tr = reg_prep.fit_transform(fe_tr)
X_reg_va = reg_prep.transform(fe_va)

y_reg_tr, y_reg_va = X_train["loan_amount"], X_val["loan_amount"]
for label, reg in [
    ("LinearRegression", LinearRegression()),
    ("Ridge", Ridge(alpha=10.0)),
    ("Lasso", Lasso(alpha=500.0, max_iter=5000)),
]:
    reg.fit(X_reg_tr, y_reg_tr)
    zeros = int(np.sum(np.isclose(reg.coef_, 0.0)))
    print(f"{label:<16} val R2={reg.score(X_reg_va, y_reg_va):.4f} | zero coefs={zeros}/{len(reg.coef_)}")

# 5. K-Means k=2..8 + segment summary
km_cols = ["annual_income", "loan_amount", "credit_score"]
km_X = StandardScaler().fit_transform(df[km_cols])
inertias, sils = [], []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(km_X)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(km_X, labels))
    print(f"k={k} silhouette={sils[-1]:.4f}")

best_k = 4
km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df_seg = df.copy()
df_seg["cluster"] = km_best.fit_predict(km_X)
print(f"\nK-Means (k={best_k}) segment means:")
print(df_seg.groupby("cluster")[km_cols + ["default"]].mean().round(2).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(range(2, 9), inertias, marker="o")
ax1.set_title("Elbow Curve")
ax2.plot(range(2, 9), sils, marker="s")
ax2.set_title("Silhouette Scores")
plt.tight_layout()
plt.savefig("reports/task3_kmeans.png", dpi=150)
plt.close()