import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Create useful date features and drop the original date columns."""
    def __init__(self, signup_col="signup_date", last_purchase_col="last_purchase_date"):
        self.signup_col = signup_col
        self.last_purchase_col = last_purchase_col
        self.reference_date_ = None

    def fit(self, X, y=None):
        X_ = pd.DataFrame(X).copy()
        last_purchase = pd.to_datetime(X_[self.last_purchase_col], errors="coerce")
        signup = pd.to_datetime(X_[self.signup_col], errors="coerce")
        max_last = last_purchase.max()
        max_signup = signup.max()
        self.reference_date_ = max_last if pd.notna(max_last) else max_signup
        if pd.isna(self.reference_date_):
            self.reference_date_ = pd.Timestamp.today().normalize()
        return self

    def transform(self, X):
        X_ = pd.DataFrame(X).copy()
        signup = pd.to_datetime(X_[self.signup_col], errors="coerce")
        last_purchase = pd.to_datetime(X_[self.last_purchase_col], errors="coerce")
        ref = self.reference_date_

        X_["customer_tenure_days"] = (ref - signup).dt.days
        X_["days_since_last_purchase"] = (ref - last_purchase).dt.days
        X_["signup_year"] = signup.dt.year
        X_["signup_month"] = signup.dt.month
        X_["last_purchase_year"] = last_purchase.dt.year
        X_["last_purchase_month"] = last_purchase.dt.month

        X_ = X_.drop(columns=[self.signup_col, self.last_purchase_col], errors="ignore")
        return X_


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop irrelevant columns such as unique identifiers."""
    def __init__(self, columns=None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_ = pd.DataFrame(X).copy()
        return X_.drop(columns=self.columns, errors="ignore")


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric outliers using the IQR rule learned on training data."""
    def __init__(self, factor=1.5):
        self.factor = factor
        self.bounds_ = {}

    def fit(self, X, y=None):
        X_ = pd.DataFrame(X).copy()
        num_cols = X_.select_dtypes(include=[np.number]).columns
        self.bounds_ = {}
        for col in num_cols:
            q1 = X_[col].quantile(0.25)
            q3 = X_[col].quantile(0.75)
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        X_ = pd.DataFrame(X).copy()
        for col, (low, high) in self.bounds_.items():
            if col in X_.columns:
                X_[col] = X_[col].clip(lower=low, upper=high)
        return X_
