import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "application_date" in out.columns:
        dt = pd.to_datetime(out["application_date"], errors="coerce")
        out["app_month"] = dt.dt.month.fillna(0).astype(int)
        out["app_dayofweek"] = dt.dt.dayofweek.fillna(0).astype(int)
        out = out.drop(columns=["application_date"])

    if {"annual_income", "loan_amount"}.issubset(out.columns):
        inc = pd.to_numeric(out["annual_income"], errors="coerce").clip(lower=0)
        loan = pd.to_numeric(out["loan_amount"], errors="coerce").clip(lower=0)
        out["income_to_loan"] = inc / (loan + 1.0)
        out["log_annual_income"] = np.log1p(inc)

    return out