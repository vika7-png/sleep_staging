import numpy as np
import pytest

import config
from src import train
from src.split import INNER_FOLDS, OUTER_FOLDS, assign_folds, inner_folds

GROUPS = list(config.SUBJECTS_BY_AGE_GROUP.values())
FOLDS = assign_folds(GROUPS, OUTER_FOLDS)


def people_in(folds, k):
    return {s for s, f in folds.items() if f == k}


def test_everyone_is_held_out_exactly_once():
    assert sorted(FOLDS) == sorted(config.PROJECT_SUBJECTS)


@pytest.mark.parametrize("fold", range(OUTER_FOLDS))
def test_each_fold_holds_one_person_per_age_group(fold):
    held_out = people_in(FOLDS, fold)
    assert [len(held_out & set(people)) for people in GROUPS] == [1, 1, 1, 1]


@pytest.mark.parametrize("fold", range(OUTER_FOLDS))
def test_inner_split_never_contains_held_out_people(fold):
    held_out = people_in(FOLDS, fold)
    inner = inner_folds(GROUPS, held_out)
    assert set(inner) == set(config.PROJECT_SUBJECTS) - held_out
    for k in range(INNER_FOLDS):
        assert [len(people_in(inner, k) & set(g)) for g in GROUPS] == [1, 1, 1, 1]


@pytest.mark.parametrize("fold", range(OUTER_FOLDS))
def test_no_person_is_in_both_train_and_test(fold, monkeypatch):
    """Watch the rows that actually reach the model in every fit."""
    subject = np.repeat(config.PROJECT_SUBJECTS, 3)
    X = subject[:, None].astype(float)
    y = np.tile([0, 1, 2], len(config.PROJECT_SUBJECTS))
    fits = []

    def spy(name, weighted, X, y, train_rows, test_rows):
        fits.append((set(subject[train_rows]), set(subject[test_rows])))
        return np.zeros((test_rows.sum(), 5))

    monkeypatch.setattr(train, "load_table", lambda s: ({"subject": subject}, X, y))
    monkeypatch.setattr(train, "fit_predict", spy)
    train.run_fold("logistic", False, fold, GROUPS)

    held_out = people_in(FOLDS, fold)
    assert len(fits) == 1 + INNER_FOLDS
    assert fits[0][1] == held_out
    for train_people, test_people in fits:
        assert not train_people & test_people
        assert not train_people & held_out
    for _, test_people in fits[1:]:
        assert not test_people & held_out
