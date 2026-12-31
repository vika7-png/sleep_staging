import numpy as np
import pytest

import config
from src import triage


def test_threshold_is_the_lowest_that_meets_the_limit():
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, False, True, True, False])
    # Running error from the top: 0, 1/2, 1/3, 1/4, 2/5
    assert triage.pick_threshold(confidence, correct, 0.25) == 0.6
    assert triage.pick_threshold(confidence, correct, 0.10) == 0.9


def test_threshold_never_splits_a_tie():
    confidence = np.array([0.9, 0.8, 0.8])
    correct = np.array([True, True, False])
    assert triage.pick_threshold(confidence, correct, 0.1) == 0.9


def test_nothing_is_automated_when_no_threshold_works():
    cut = triage.pick_threshold(np.array([0.9, 0.8]), np.array([False, False]), 0.05)
    assert cut == np.inf
    assert triage.share_and_error(np.array([0.9, 0.8]) >= cut, np.zeros(2, bool)) == (0, 0)


def test_bootstrap_resamples_whole_people():
    subject = np.repeat([1, 2, 3], [5, 7, 9])
    rng = np.random.default_rng(config.SEED)
    for _ in range(20):
        w = triage.resample_people(subject, rng)
        per_person = [set(w[subject == s]) for s in (1, 2, 3)]
        assert all(len(weights) == 1 for weights in per_person)
        assert sum(weights.pop() for weights in per_person) == 3


def test_sleep_period_drops_padding_but_keeps_wake_between():
    stage = np.array(["W", "N1", "W", "N2", "W", "W", "REM", "W"])
    subject, night = np.ones(8, int), np.array([1] * 5 + [2] * 3)
    assert triage.in_sleep_period(subject, night, stage).tolist() == [
        False, True, True, True, False, False, True, False
    ]


@pytest.fixture
def fake_predictions():
    """Ten people, five folds, random probabilities."""
    rng = np.random.default_rng(config.SEED)
    subject = np.repeat(np.arange(10), 40)
    fold = subject % 5
    data = {
        "subject": subject, "night": np.ones(400, int), "segment": np.arange(400),
        "stage": rng.choice(triage.STAGES, 400), "fold": fold,
    }
    for kind in ("plain", "weighted"):
        data[f"{kind}_outer"] = rng.dirichlet(np.ones(5), 400)
        inner = rng.dirichlet(np.ones(5), (5, 400))
        inner[fold == np.arange(5)[:, None]] = np.nan
        data[f"{kind}_inner"] = inner
    return data


def test_held_out_labels_cannot_change_their_own_threshold(fake_predictions):
    data = fake_predictions
    y = np.array([triage.STAGES.index(s) for s in data["stage"]])
    held_out = data["fold"] == 0
    changed = np.where(held_out, (y + 1) % 5, y)
    _, before, choice_before = triage.choose_on_inner(data, y)
    _, after, choice_after = triage.choose_on_inner(data, changed)
    assert choice_before[0] == choice_after[0]
    for limit in triage.ERROR_LIMITS:
        assert (before[limit][held_out] == after[limit][held_out]).all()


def test_simplest_model_wins_unless_clearly_beaten():
    def pick(**shares):
        return triage.headline_model({k: {"inner_share": v} for k, v in shares.items()})

    assert pick(logistic=0.500, xgboost=0.505, average=0.509) == "logistic"
    assert pick(logistic=0.50, xgboost=0.55, average=0.555) == "xgboost"
    assert pick(logistic=0.50, xgboost=0.55, average=0.57) == "average"
