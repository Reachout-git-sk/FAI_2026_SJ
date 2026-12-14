# student_project/student_project.py
"""
CS4100/5100 Phase 1: Student Success Prediction.

Predicts at_risk = 1 if final grade G3 < 10, else 0.
"""

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """Load the student dataset as a pandas DataFrame, auto-detecting the separator."""
    if path is None:
        candidates = [
            REPO_ROOT / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat.csv",
            REPO_ROOT / "student-mat.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError("No student-mat CSV found in the repo root or datasets/.")
    with open(path, encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """Return summary statistics: mean of G3 and median of absences."""
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """Return the correlation matrix of the numeric columns."""
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Build the modeling table: impute missing values, one-hot encode categoricals,
    scale numeric columns to [0, 1], drop grade columns (leakage), and add at_risk.
    """
    y = (df["G3"] < 10).astype(int).reset_index(drop=True)
    features = df.drop(columns=GRADE_COLS + ["at_risk"], errors="ignore").reset_index(drop=True)

    for col in features.columns:
        if not pd.api.types.is_numeric_dtype(features[col]):
            features[col] = features[col].fillna(features[col].mode().iloc[0])
        else:
            features[col] = features[col].fillna(features[col].median())

    features = pd.get_dummies(features, drop_first=True, dtype=int)

    numeric = features.select_dtypes(include=np.number).columns
    mins = features[numeric].min()
    spans = (features[numeric].max() - mins).replace(0, 1)
    features[numeric] = (features[numeric] - mins) / spans

    features["at_risk"] = y
    return features


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """Fit a Pipeline of a median imputer ("preprocessor") and a GradientBoostingClassifier."""
    model = Pipeline([
        ("preprocessor", SimpleImputer(strategy="median")),
        ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - np.sum(p ** 2)


class DecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.tree = self._build(X, y, depth=0)
        return self

    def _leaf(self, y):
        return {"leaf": True, "label": Counter(y.tolist()).most_common(1)[0][0]}

    def _build(self, X, y, depth):
        if len(np.unique(y)) == 1 or (self.max_depth is not None and depth >= self.max_depth):
            return self._leaf(y)
        feature, threshold = self._best_split(X, y)
        if feature is None:
            return self._leaf(y)
        mask = X[:, feature] <= threshold
        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def _best_split(self, X, y):
        """Pick the (feature, threshold) with the largest Gini impurity decrease."""
        best_gain, best_feature, best_threshold = 0.0, None, None
        parent = _gini(y)
        n = len(y)
        for feature in range(X.shape[1]):
            column = X[:, feature]
            thresholds = np.unique(np.quantile(column, np.linspace(0.05, 0.95, 10)))
            for threshold in thresholds:
                mask = column <= threshold
                n_left = mask.sum()
                if n_left == 0 or n_left == n:
                    continue
                child = (n_left / n) * _gini(y[mask]) + ((n - n_left) / n) * _gini(y[~mask])
                gain = parent - child
                if gain > best_gain:
                    best_gain, best_feature, best_threshold = gain, feature, threshold
        return best_feature, best_threshold

    def predict(self, X):
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predict.")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row) for row in X])

    def _predict_one(self, row):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        return node["label"]


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(y)
        self.classes_ = np.unique(y)
        size = n if self.sample_size is None else min(int(self.sample_size), n)
        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=size, replace=True)  # bootstrap sample
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predict.")
        X = np.asarray(X, dtype=float)
        votes = np.array([tree.predict(X) for tree in self.trees])  # (n_estimators, n_rows)
        return np.array([Counter(col.tolist()).most_common(1)[0][0] for col in votes.T])

    def predict_proba(self, X):
        """Fraction of trees voting for each class (columns follow self.classes_)."""
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predict_proba.")
        X = np.asarray(X, dtype=float)
        votes = np.array([tree.predict(X) for tree in self.trees])
        return np.column_stack([(votes == c).mean(axis=0) for c in self.classes_])
