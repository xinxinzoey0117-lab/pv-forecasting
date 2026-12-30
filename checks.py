"""Window and seed checks. Use the same full-history eligible rows for all lengths."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from analysis import active, models, res, val
from metrics import (
    ForecastArchive,
    a,
    b,
    block,
    choose,
    ci,
    counts,
    i,
    load,
    ratios,
    rm,
    s,
    test,
    y,
)
from prepare import sites


def check():
    rows = []
    for steps, seed in [(24, 42), (48, 42), (96, 42), (96, 123), (96, 2026)]:
        name = "GRU1" if (steps, seed) == (96, 42) else f"check_{steps}_{seed}1"
        p = load(name)
        rows.append(
            [steps // 4, seed, rm(p, val), rm(p, test), rm(p, test, 1), rm(p, test, 16)]
        )
    pd.DataFrame(rows, columns="hours seed val test h15 h240".split()).to_csv(
        res / "robust.csv", index=False
    )
    seeds = []
    for n in models[2:]:
        for seed in (42, 123, 2026):
            if seed == 42:
                key = n if n == "ExtraTrees" else n + "1"
            elif n == "ExtraTrees":
                key = f"{n}_{seed}"
            else:
                key = ("" if n == "GRU" else n) + f"check_96_{seed}1"
            pred = load(key)
            seeds.append([n, seed, rm(pred, val), rm(pred, test)])
    pd.DataFrame(seeds, columns=["model", "seed", "validation", "test"]).to_csv(
        res / "seed_results.csv", index=False
    )
    diff = []
    make = block(test, True)
    for _, length, lo, hi in ci(
        "power", make(load("GRU"), None), make(load("ExtraTrees"), None)
    ):
        diff.append([length, lo, hi])
    pd.DataFrame(diff, columns=["days", "low", "high"]).to_csv(
        res / "gru_minus_tree.csv", index=False
    )
    comp = []
    detail = []
    for name in models:
        p = load(name)
        if name != "Persistence":
            ok, seq = ForecastArchive(p).align(2, 4, 3)
            score = (-np.diff(seq[:, 0])).max(1)
            lab = (-np.diff(y[:, 2:7])).max(1) >= 0.1 - 1e-12
            keep = ok & (a[:, 2:7] > 0.02).all(1)
            tau = choose(score, lab, keep & (b == 2))
            for j in sites:
                r = keep & test & (s == j)
                comp.append(
                    [
                        name,
                        j,
                        tau,
                        average_precision_score(lab[r], score[r]),
                        *ratios(counts(lab[r], score[r] >= tau)),
                    ]
                )
        times = (i[:, None] + np.arange(1, 17)) % 96 / 4
        for j in sites:
            indices = (s == j) & test
            for h in range(16):
                r = indices & active[:, h]
                e = 100 * (p[r, h] - y[r, h + 1])
                for k in range(5):
                    sub = e[np.digitize(times[r, h], [10, 12, 14, 16]) == k]
                    if len(sub):
                        detail.append(
                            [name, j, k, h + 1, len(sub), np.sqrt(np.mean(sub**2))]
                        )
    pd.DataFrame(comp, columns="model site tau ap csi precision recall".split()).to_csv(
        res / "latest_by_model.csv", index=False
    )
    pd.DataFrame(detail, columns="model site hour h n rmse".split()).to_csv(
        res / "time_detail.csv", index=False
    )
    tab = pd.read_csv(res / "power_site.csv").query("h==0")
    rows = []
    for name, d in tab.groupby("model"):
        for k in sites:
            rows.append([name, str(k), d.loc[d.site != k, "rmse"].mean()])
        rows.append([name, "pooled", np.sqrt(np.average(d.rmse**2, weights=d.n))])
    pd.DataFrame(rows, columns=["model", "omit", "rmse"]).to_csv(
        res / "leave_out.csv", index=False
    )


if __name__ == "__main__":
    check()
