import numpy as np
import pandas as pd

from student_project.phase2 import (
    StackedEnsemble,
    gb_with_feature_selection,
    run_online_experiment,
    train_mlp_pipeline,
)
from student_project.student_project import RandomForest, load_data, preprocess_data


def _small_processed():
    proc = preprocess_data(load_data())  # mini dataset keeps these tests fast
    return proc.drop(columns=["at_risk"]), proc["at_risk"]


def test_random_forest_predict_proba_rows_sum_to_one():
    X, y = _small_processed()
    rf = RandomForest(n_estimators=5, max_depth=3, random_state=42).fit(X.values, y.values)
    proba = rf.predict_proba(X.values)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_feature_selection_pipeline_has_select_step():
    X, y = _small_processed()
    model = gb_with_feature_selection(X, y, C_grid=(0.1, 1.0))
    assert "select" in model.named_steps
    assert len(model.predict(X)) == len(y)


def test_mlp_pipeline_predicts_probabilities():
    X, y = _small_processed()
    model = train_mlp_pipeline(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_stacked_ensemble_outputs_probabilities():
    X, y = _small_processed()
    stack = StackedEnsemble(n_splits=3).fit(X, y)
    proba = stack.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_online_experiment_returns_one_row_per_step():
    X, y = _small_processed()
    curve = run_online_experiment(X, y, X, y, n_batches=2, base_frac=0.5)
    assert len(curve) == 3  # base step + 2 batches
    assert list(curve["n_seen"]) == sorted(curve["n_seen"])
    assert curve["n_seen"].iloc[-1] == len(y)
