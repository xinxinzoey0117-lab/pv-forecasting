"""Shared-design regression, feature removals and direct event benchmark."""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from metrics import rm, y, z
from prepare import out
from train import X, Y, idx, res, tr, va


# Both tasks use the same fitted design selected in the power comparison.
MATCHED = dict(n_estimators=96, max_depth=22, min_samples_leaf=5,
               max_features=0.65, n_jobs=3, random_state=42)


def classify():
    """Pair the two tree tasks on the same inputs, training rows and tree settings."""
    for delta in [0.1, 0.05, 0.15]:
        label = (-np.diff(z["y"][tr, 2:7])).max(1) >= delta - 1e-12
        clf = ExtraTreesClassifier(
            **MATCHED, criterion="gini"
        )
        scores = clf.fit(X[tr], label).predict_proba(X[idx])[:, 1]
        np.save(out / f"direct{delta}", scores)
        print(delta, scores.shape, flush=True)
        del clf


def run():
    np.save(out / "Persistence", np.repeat(y[:, :1], 16, axis=1))
    rows = []

    def record(name, params, start, p):
        val = rm(p, va)
        if val < min([r["val"] for r in rows if r["model"] == name] + [np.inf]):
            np.save(out / name, p)
        rows.append(
            dict(
                model=name,
                config=str(params),
                val=val,
                seconds=time.monotonic() - start,
            )
        )
        pd.DataFrame(rows).to_csv(res / "trees.csv", index=False)
        print(rows[-1], flush=True)

    scale = StandardScaler().fit(X[tr])
    u = scale.transform(X[tr]).astype(float)
    w = scale.transform(X[idx]).astype(float)
    for k in range(-4, 5):
        start = time.monotonic()
        p = Ridge(alpha=10.0**k).fit(u, Y[tr]).predict(w)
        record("Ridge", 10.0**k, start, p)
    del u, w
    for name, depth, leaf, ratio, counts_ in [
        ("ExtraTrees", MATCHED["max_depth"], MATCHED["min_samples_leaf"],
         MATCHED["max_features"], [48, MATCHED["n_estimators"]]),
        ("ExtraTrees", 12, 10, 0.35, [48, 96]),
        ("ExtraTrees", 32, 3, 0.35, [48, 96]),
        ("ExtraTrees", 20, 10, 0.65, [48, 96]),
        ("ABCD", 22, 5, 0.65, [48]),
        ("ABC", 22, 5, 0.65, [48]),
        ("ABD", 22, 5, 0.65, [48]),
        ("ACD", 22, 5, 0.65, [48]),
    ]:
        if name == "ABCD":
            continue
        keep = np.r_[
            [name == "ExtraTrees" or c[0] in name for c in z["cols"]], np.ones(32, bool)
        ]
        xx = X[:, keep]
        start = time.monotonic()
        model = ExtraTreesRegressor(
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=ratio,
            random_state=42,
            n_jobs=3,
            warm_start=True,
        )
        for n in counts_:
            model.set_params(n_estimators=n).fit(xx[tr], Y[tr])
            pred = model.predict(xx[idx])
            record(name, (n, depth, leaf, ratio), start, pred)
            if depth == 22 and n == 48 and name == "ExtraTrees":
                np.save(out / "ABCD", pred)
        del model
    classify()


if __name__ == "__main__":
    run()
