"""Train both models and save their predictions on unseen people.

Run: python -m src.train

For each outer fold, four people are held out. Two kinds of prediction are saved:
  outer: for the held-out people, from a model trained on the other 16
  inner: for those 16 people, from a second split by person among them
Thresholds and class weights are chosen from the inner predictions only.
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config
from src.features import DB_PATH
from src.split import OUTER_FOLDS, assign_folds, inner_folds

STAGES = ["W", "N1", "N2", "N3", "REM"]
MODELS = ["logistic", "xgboost"]
WORKERS = 2
THREADS = 4
KEYS = ["subject", "night", "segment", "stage"]


def make_model(name):
    """Settings were fixed on 15 people who are not among the project's 20."""
    if name == "logistic":
        return make_pipeline(
            StandardScaler(), LogisticRegression(alpha=100, max_iter=1000)
        )
    return XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.1,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.3,
        n_jobs=THREADS,
        random_state=config.SEED,
    )


def load_table(subjects):
    """Return the context table for these people as (keys, X, y)."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        table = con.execute(
            "SELECT * FROM context WHERE list_contains(?, subject) "
            "ORDER BY subject, night, segment",
            [list(subjects)],
        ).fetchnumpy()
    keys = {k: np.asarray(table[k]) for k in KEYS}
    keys["stage"] = keys["stage"].astype(str)
    X = np.stack([table[c] for c in table if c not in KEYS], axis=1).astype(np.float32)
    y = np.array([STAGES.index(s) for s in keys["stage"]])
    return keys, X, y


def fit_predict(name, weighted, X, y, train, test):
    """Train on one set of rows and return stage probabilities for another."""
    model = make_model(name)
    weights = compute_sample_weight("balanced", y[train]) if weighted else None
    step = "logisticregression__sample_weight" if name == "logistic" else "sample_weight"
    model.fit(X[train], y[train], **{step: weights})
    return model.predict_proba(X[test])


def run_fold(name, weighted, fold, groups, inner=True):
    """Return (outer, inner) predictions for one outer fold; NaN where unused."""
    keys, X, y = load_table([s for people in groups for s in people])
    subject = keys["subject"]
    folds = assign_folds(groups, OUTER_FOLDS)
    held_out = [s for s, f in folds.items() if f == fold]
    test = np.isin(subject, held_out)

    outer = np.full((len(y), len(STAGES)), np.nan)
    outer[test] = fit_predict(name, weighted, X, y, ~test, test)

    inner_predictions = np.full_like(outer, np.nan)
    if inner:
        second = inner_folds(groups, held_out)
        for k in sorted(set(second.values())):
            inner_test = np.isin(subject, [s for s, f in second.items() if f == k])
            inner_train = ~test & ~inner_test
            inner_predictions[inner_test] = fit_predict(
                name, weighted, X, y, inner_train, inner_test
            )
    return outer, inner_predictions


def predictions_path(name):
    return config.DATA_DIR / f"predictions_{name}.npz"


def train_all(name, groups, weightings=(False, True), inner=True):
    """Return every prediction array for one model."""
    keys, _, _ = load_table([s for people in groups for s in people])
    folds = assign_folds(groups, OUTER_FOLDS)
    keys["fold"] = np.array([folds[s] for s in keys["subject"]])
    jobs = list(itertools.product(weightings, range(OUTER_FOLDS)))
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run_fold, name, w, f, groups, inner) for w, f in jobs]
        results = dict(zip(jobs, [f.result() for f in futures]))
    for w in weightings:
        kind = "weighted" if w else "plain"
        per_fold = [results[w, f] for f in range(OUTER_FOLDS)]
        keys[f"{kind}_outer"] = np.nansum([outer for outer, _ in per_fold], axis=0)
        keys[f"{kind}_inner"] = np.stack([i for _, i in per_fold])
    return keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", default=MODELS, help=f"from {MODELS}")
    groups = list(config.SUBJECTS_BY_AGE_GROUP.values())
    for name in parser.parse_args().models:
        np.savez_compressed(predictions_path(name), **train_all(name, groups))
        print(f"Saved {predictions_path(name).name}")
