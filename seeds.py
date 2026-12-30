"""Stability check of frozen configurations, separate from primary selection."""

import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from prepare import out
from train import X, Y, idx, neural, tr


def replicate(n):
    for seed in (123, 2026):
        if n == "ExtraTrees":
            model = ExtraTreesRegressor(
                n_estimators=96,
                max_depth=22,
                min_samples_leaf=5,
                max_features=0.65,
                random_state=seed,
                n_jobs=3,
            )
            p = model.fit(X[tr], Y[tr]).predict(X[idx])
            np.save(out / f"{n}_{seed}", p)
        else:
            neural(n, seed, 96, True)


if __name__ == "__main__":
    replicate(sys.argv[1])
