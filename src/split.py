"""Split by person. A person is never in both the training and held-out set."""
import numpy as np

import config

OUTER_FOLDS = 5
INNER_FOLDS = 4


def assign_folds(groups, n_folds, seed=config.SEED):
    """Deal each age group's people across the folds. Returns {subject: fold}."""
    rng = np.random.default_rng(seed)
    return {
        int(subject): i % n_folds
        for people in groups
        for i, subject in enumerate(rng.permutation(people))
    }


def inner_folds(groups, held_out):
    """Split the people left after removing the held-out ones."""
    remaining = [[s for s in people if s not in held_out] for people in groups]
    return assign_folds(remaining, INNER_FOLDS)
