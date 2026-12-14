# student_project/phase2.py
"""
CS5100 Phase 2 (solo track, 4 scope points). Extensions layered on top of Phase 1:

  1. Feature selection (1 pt):  L1 logistic regression (SelectFromModel) in front of the GB pipeline.
  2. Stacking (1 pt):           Phase 1 Random Forest + Phase 1 Gradient Boosting + logistic
                                regression, combined by a logistic-regression meta-learner.
  3. Online learning (2 pts):   a base model that receives new data in batches over time,
                                compared with a frozen model and a full retrain.
  4. Neural network (3 pts):    multilayer perceptron, compared on the same splits.
"""

from sklearn import __version__ as SKLEARN_VERSION
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .student_project import (
    RANDOM_STATE,
    REPO_ROOT,
    load_data,
    preprocess_data,
)

FULL_PATH = REPO_ROOT / "datasets" / "student-mat.csv"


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
