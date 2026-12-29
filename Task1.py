from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import get_splits, load_data

Path("reports").mkdir(exist_ok=True)
df = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = get_splits(df)
print(f"Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

num_cols = X_train.select_dtypes(include=[np.number]).columns
X_tr = X_train[num_cols].fillna(X_train[num_cols].median())
X_va = X_val[num_cols].fillna(X_train[num_cols].median())

# 1. Decision Tree overfitting curve
depths = [1, 3, 5, 10, None]
tr_scores, va_scores = [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_train)
    tr_acc = accuracy_score(y_train, dt.predict(X_tr))
    va_acc = accuracy_score(y_val, dt.predict(X_va))
    tr_scores.append(tr_acc)
    va_scores.append(va_acc)
    print(f"Depth {str(d):>4}: train {tr_acc:.4f} val {va_acc:.4f}")

plt.figure(figsize=(7, 4))
plt.plot([str(d) for d in depths], tr_scores, marker="o", label="Train")
plt.plot([str(d) for d in depths], va_scores, marker="s", label="Validation")
plt.title("Decision Tree Overfitting")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("reports/task1_overfitting.png", dpi=150)
plt.close()

# 2. 5-fold CV (scaler inside Pipeline to prevent leakage)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
cv_scores = cross_val_score(cv_pipe, X_tr, y_train, cv=cv, scoring="accuracy")
print(f"CV: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

# 3. Leakage comparison (scaling full dataset before CV)
X_all_scaled = StandardScaler().fit_transform(df[num_cols].fillna(df[num_cols].median()))
leaked_scores = cross_val_score(LogisticRegression(max_iter=1000), X_all_scaled, df["default"], cv=cv, scoring="accuracy")
print(f"Leaked CV: {leaked_scores.mean():.4f} +/- {leaked_scores.std():.4f}")