# student_project/phase2.py
"""
CS5100 Phase 2 (pair project, 7 scope points). Extensions layered on top of Phase 1:

  1. Feature selection (1 pt):  L1 logistic regression (SelectFromModel) in front of the GB pipeline.
  2. Stacking (1 pt):           Phase 1 Random Forest + Phase 1 Gradient Boosting + logistic
                                regression, combined by a logistic-regression meta-learner.
  3. Online learning (2 pts):   a base model that receives new data in batches over time,
                                compared with a frozen model and a full retrain.
  4. Neural network (3 pts):    multilayer perceptron, compared on the same splits.
"""

import copy

import numpy as np
import pandas as pd
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .student_project import (
    RANDOM_STATE,
    REPO_ROOT,
    RandomForest,
    load_data,
    preprocess_data,
    train_gb_pipeline,
)

FULL_PATH = REPO_ROOT / "datasets" / "student-mat.csv"
SEEDS = [42, 43, 44, 45, 46]
RF_PARAMS = {"n_estimators": 25, "max_depth": 5, "random_state": RANDOM_STATE}


def load_full_processed():
    """Full UCI dataset (395 rows) through the Phase 1 preprocessing."""
    proc = preprocess_data(load_data(FULL_PATH))
    return proc.drop(columns=["at_risk"]), proc["at_risk"]


def evaluate(model, X_test, y_test):
    """Return (F1, ROC-AUC) of a fitted model on the test split."""
    proba = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, (proba >= 0.5).astype(int), zero_division=0)
    return f1, roc_auc_score(y_test, proba)


# -------------------------
# 1. Feature selection
# -------------------------
def _l1_logreg():
    """L1-regularized logistic regression. scikit-learn 1.8+ uses l1_ratio=1; older versions use penalty="l1"."""
    major, minor = (int(p) for p in SKLEARN_VERSION.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=1000)
    return LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000)


def gb_with_feature_selection(X_train, y_train, C_grid=(0.1, 0.3, 1.0, 3.0)):
    """
    GB pipeline with embedded feature selection: L1-regularized logistic regression keeps
    features with non-zero (above-mean) coefficients. The L1 strength C is chosen by inner
    3-fold CV on the training split only (no test leakage).
    """
    pipe = Pipeline([
        ("preprocessor", SimpleImputer(strategy="median")),
        ("select", SelectFromModel(_l1_logreg())),
        ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, {"select__estimator__C": list(C_grid)}, cv=inner_cv, scoring="f1")
    search.fit(X_train, y_train)
    return search.best_estimator_


# -------------------------
# 1b. Neural network (3 pts, "some other model")
# -------------------------
def train_mlp_pipeline(X_train, y_train, alpha_grid=(1e-2, 1e-1, 1.0, 3.0)):
    """
    Small multilayer perceptron (one hidden layer, L-BFGS solver, suited to small tabular data).
    The L2 penalty alpha is chosen by inner 3-fold CV on the training split only.
    """
    pipe = Pipeline([
        ("preprocessor", SimpleImputer(strategy="median")),
        ("classifier", MLPClassifier(hidden_layer_sizes=(16,), solver="lbfgs", max_iter=2000,
                                     random_state=RANDOM_STATE)),
    ])
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, {"classifier__alpha": list(alpha_grid)}, cv=inner_cv, scoring="roc_auc")
    search.fit(X_train, y_train)
    return search.best_estimator_


# -------------------------
# 2. Stacking
# -------------------------
BASE_FITTERS = {
    "gb": lambda X, y: train_gb_pipeline(X, y),
    "rf": lambda X, y: RandomForest(**RF_PARAMS).fit(X, y),
    "logreg": lambda X, y: LogisticRegression(max_iter=1000).fit(X, y),
}


class StackedEnsemble:
    """Stacked generalization (Wolpert, 1992): base models' out-of-fold probabilities feed a meta-learner."""

    def __init__(self, n_splits=5, random_state=RANDOM_STATE):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = pd.Series(np.asarray(y))
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof = np.zeros((len(y), len(BASE_FITTERS)))
        for tr, va in skf.split(X, y):
            for j, fit in enumerate(BASE_FITTERS.values()):
                model = fit(X.iloc[tr], y.iloc[tr])
                oof[va, j] = model.predict_proba(X.iloc[va])[:, 1]
        self.base_ = {name: fit(X, y) for name, fit in BASE_FITTERS.items()}
        self.meta_ = LogisticRegression(max_iter=1000).fit(oof, y)
        return self

    def predict_proba(self, X):
        X = pd.DataFrame(X)
        Z = np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_.values()])
        return self.meta_.predict_proba(Z)


# -------------------------
# 3. Online learning
# -------------------------
def run_online_experiment(X_train, y_train, X_test, y_test, n_batches=4, base_frac=0.4, seed=RANDOM_STATE):
    """
    Simulate data arriving over time. The base set is available at t=0; the rest arrives
    in n_batches. Three strategies are compared on the same fixed test split:
      frozen  - trained once on the base set, never updated
      online  - SGD logistic regression updated with partial_fit on each new batch
      retrain - Gradient Boosting refit from scratch on all data seen so far
    """
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(y_train))
    n_base = int(base_frac * len(order))
    base_idx, stream = order[:n_base], np.array_split(order[n_base:], n_batches)

    online = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)
    online.partial_fit(X_train.iloc[base_idx], y_train.iloc[base_idx], classes=[0, 1])
    frozen = copy.deepcopy(online)
    seen = list(base_idx)
    retrain = train_gb_pipeline(X_train.iloc[seen], y_train.iloc[seen])

    def row(step, retrain_model):
        f1_f, auc_f = evaluate(frozen, X_test, y_test)
        f1_o, auc_o = evaluate(online, X_test, y_test)
        f1_r, auc_r = evaluate(retrain_model, X_test, y_test)
        return {
            "step": step, "n_seen": len(seen),
            "frozen_f1": f1_f, "frozen_auc": auc_f,
            "online_f1": f1_o, "online_auc": auc_o,
            "retrain_f1": f1_r, "retrain_auc": auc_r,
        }

    rows = [row(0, retrain)]
    for t, batch in enumerate(stream, start=1):
        online.partial_fit(X_train.iloc[batch], y_train.iloc[batch])
        seen.extend(batch)
        retrain = train_gb_pipeline(X_train.iloc[seen], y_train.iloc[seen])
        rows.append(row(t, retrain))
    return pd.DataFrame(rows)


# -------------------------
# Experiment driver
# -------------------------
def run_all(out_dir=REPO_ROOT / "results"):
    """Repeated 70/30 stratified splits on the full dataset; writes CSVs to out_dir."""
    out_dir.mkdir(exist_ok=True)
    X, y = load_full_processed()
    per_seed, online_runs = [], []
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        models = {
            "dummy_most_frequent": DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr),
            "phase1_gb": train_gb_pipeline(X_tr, y_tr),
            "phase1_rf_scratch": RandomForest(**RF_PARAMS).fit(X_tr.values, y_tr.values),
            "ext_gb_feature_selection": gb_with_feature_selection(X_tr, y_tr),
            "ext_stacking": StackedEnsemble(random_state=seed).fit(X_tr, y_tr),
            "ext_mlp_neural_net": train_mlp_pipeline(X_tr, y_tr),
        }
        for name, model in models.items():
            f1, auc = evaluate(model, X_te, y_te)
            per_seed.append({"seed": seed, "model": name, "f1": f1, "roc_auc": auc})
        online = run_online_experiment(X_tr, y_tr, X_te, y_te, seed=seed)
        online.insert(0, "seed", seed)
        online_runs.append(online)

    per_seed_df = pd.DataFrame(per_seed)
    summary = per_seed_df.groupby("model")[["f1", "roc_auc"]].agg(["mean", "std"]).round(3)
    online_df = pd.concat(online_runs)
    online_summary = online_df.drop(columns="seed").groupby("step").mean().round(3).reset_index()

    per_seed_df.to_csv(out_dir / "phase2_per_seed.csv", index=False)
    summary.to_csv(out_dir / "phase2_summary.csv")
    online_df.to_csv(out_dir / "online_per_seed.csv", index=False)
    online_summary.to_csv(out_dir / "online_summary.csv", index=False)
    return summary, online_summary


if __name__ == "__main__":
    s, o = run_all()
    print(s.to_string())
    print()
    print(o.to_string(index=False))
