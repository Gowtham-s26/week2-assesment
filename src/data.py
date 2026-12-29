from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(csv_path: str | None = None, n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_samples, freq="6h")
    annual_income = rng.lognormal(mean=10.8, sigma=0.55, size=n_samples).round(2)
    loan_amount = (annual_income * rng.uniform(0.15, 1.25, size=n_samples)).round(2)
    credit_score = np.clip(rng.normal(675, 60, size=n_samples), 300, 850).round(0)
    dti_ratio = np.clip(loan_amount / np.maximum(annual_income, 1.0) * 0.7, 0.05, 0.95).round(4)

    education = rng.choice(["HighSchool", "Bachelors", "Masters", "PhD"], size=n_samples, p=[0.25, 0.45, 0.22, 0.08])
    employment_type = rng.choice(["Salaried", "SelfEmployed", "Contract"], size=n_samples, p=[0.65, 0.23, 0.12])
    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.42, 0.46, 0.12])

    edu_score = pd.Series(education).map({"HighSchool": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}).to_numpy()
    logit = (
        -2.0
        + 1.5 * dti_ratio
        - 0.008 * (credit_score - 675)
        + 0.45 * (employment_type == "Contract")
        - 0.2 * edu_score
        + rng.normal(0, 0.35, size=n_samples)
    )
    probs = 1 / (1 + np.exp(-logit))
    default = (rng.uniform(0, 1, size=n_samples) < probs).astype(int)

    return pd.DataFrame({
        "application_date": dates.strftime("%Y-%m-%d"),
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "dti_ratio": dti_ratio,
        "education": education,
        "employment_type": employment_type,
        "home_ownership": home_ownership,
        "default": default,
    })


def get_splits(df: pd.DataFrame, target_col: str = "default", seed: int = 42):
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test