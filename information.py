"""Fit historical-sequence ridge with batched sufficient statistics, without materializing full design."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analysis import res
from metrics import load, rm, test, z
from prepare import data_seq
from train import X, Y, idx, raw, tr, va


def run():
    seq, ends = data_seq(z)
    win = sw(seq, 96, axis=0)
    design = StandardScaler().fit(X[tr]).transform(X)

    def rows(r):
        return np.column_stack(
            [np.ones(len(r)), design[r], win[ends[r] - 95].reshape(len(r), -1)]
        )

    size = 1 + X.shape[1] + 96 * seq.shape[1]
    gram = np.eye(size) * 0.0001
    gram[0, 0] = 0
    cross = np.zeros((size, 16))
    for r in np.array_split(tr, 64):
        x = rows(r)
        gram += x.T @ x
        cross += x.T @ Y[r]
    beta = np.linalg.solve(gram, cross)
    pred = np.concatenate([rows(r) @ beta for r in np.array_split(idx, 64)])
    early = StandardScaler().fit(raw[tr])
    plain = (
        Ridge(alpha=0.0001)
        .fit(early.transform(raw[tr]).astype(float), Y[tr])
        .predict(early.transform(raw[idx]).astype(float))
    )
    table = [
        [dim, rm(p, va), rm(p, test)]
        for dim, p in [(70, plain), (102, load("Ridge")), (size - 1, pred)]
    ]
    pd.DataFrame(table, columns=["columns", "val", "test"]).to_csv(
        res / "information.csv", index=False
    )


if __name__ == "__main__":
    run()
