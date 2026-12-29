from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import get_splits, load_data
from src.features import add_features

Path("artifacts").mkdir(exist_ok=True)
df = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = get_splits(df)

fe_tr = add_features(X_train)
ord_cols = ["education"]
ohe_cols = ["employment_type", "home_ownership"]
num_cols = [c for c in fe_tr.select_dtypes(include=[np.number]).columns if c not in ord_cols + ohe_cols]

# Verify KNNImputer on numeric columns (fit on train only)
_ = KNNImputer(n_neighbors=5).fit_transform(fe_tr[num_cols])

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("ord", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=[["HighSchool", "Bachelors", "Masters", "PhD"]], handle_unknown="use_encoded_value", unknown_value=-1)),
    ]), ord_cols),
    ("ohe", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore")),
    ]), ohe_cols),
])

pipe = Pipeline([
    ("fe", FunctionTransformer(add_features, validate=False)),
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
print(f"Pipeline CV accuracy: {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")

pipe.fit(X_train, y_train)
joblib.dump(pipe, "artifacts/pipeline.joblib")

loaded = joblib.load("artifacts/pipeline.joblib")
preds_3 = loaded.predict(X_test.iloc[:3])
print("Predictions for 3 new rows:", preds_3)