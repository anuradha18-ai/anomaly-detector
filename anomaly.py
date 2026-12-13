"""Isolation Forest logic, kept independent from Flask so it is easy to test."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

MAX_ROWS = 50_000
LABEL_NAMES = {"is_anomaly", "anomaly", "label", "is_outlier", "outlier"}


class DataError(ValueError):
    """Raised when the uploaded data cannot be analysed."""


@dataclass
class Result:
    scores: np.ndarray      # higher = more anomalous
    labels: np.ndarray      # 1 = anomaly, 0 = normal
    threshold: float        # scores above this are anomalies (0 by construction)


def split_labels(df: pd.DataFrame):
    """Separate an optional 0/1 ground-truth column (e.g. ``is_anomaly``) from the features."""
    for col in df.columns:
        if str(col).strip().lower() in LABEL_NAMES and set(df[col].dropna().unique()) <= {0, 1}:
            return df.drop(columns=col), df[col].fillna(0).astype(int).to_numpy()
    return df, None


def load_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Keep numeric columns only, impute missing values with the median."""
    if len(df) > MAX_ROWS:
        raise DataError(f"Dataset has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    numeric = df.select_dtypes(include="number").dropna(axis=1, how="all")
    if numeric.shape[1] < 2:
        raise DataError("The CSV needs at least two numeric columns.")
    if len(numeric) < 10:
        raise DataError("The CSV needs at least 10 rows.")
    return numeric.fillna(numeric.median())


def detect(X: pd.DataFrame, contamination: float, n_estimators: int,
           random_state: int = 42) -> Result:
    """Run Isolation Forest on standardised features."""
    if not 0.001 <= contamination <= 0.5:
        raise DataError("contamination must be between 0.001 and 0.5.")
    if not 10 <= n_estimators <= 500:
        raise DataError("n_estimators must be between 10 and 500.")

    scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(contamination=contamination,
                            n_estimators=n_estimators,
                            random_state=random_state, n_jobs=-1).fit(scaled)
    # decision_function is already shifted so that 0 is the contamination cut-off;
    # flip its sign so that higher = more anomalous.
    scores = -model.decision_function(scaled)
    labels = (model.predict(scaled) == -1).astype(int)
    return Result(scores=scores, labels=labels, threshold=0.0)


def explain(X: pd.DataFrame, rows, top_k: int = 3) -> dict:
    """For each row, list the features that deviate most from typical values.

    Uses a robust z-score (median / MAD) so the outliers themselves
    do not distort the baseline.
    """
    median = X.median()
    mad = (X - median).abs().median() * 1.4826
    scale = mad.where(mad > 0, X.std(ddof=0)).replace(0, 1)
    z = (X - median) / scale
    out = {}
    for i in rows:
        row = z.iloc[int(i)]
        top = row.abs().nlargest(top_k).index
        out[int(i)] = [{"feature": f, "z": round(float(row[f]), 1)} for f in top]
    return out


def evaluate(truth: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> dict:
    """Compare predictions with ground truth."""
    tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[0, 1]).ravel()
    both_classes = 0 < truth.sum() < len(truth)
    return {
        "precision": float(precision_score(truth, labels, zero_division=0)),
        "recall": float(recall_score(truth, labels, zero_division=0)),
        "f1": float(f1_score(truth, labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)) if both_classes else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
