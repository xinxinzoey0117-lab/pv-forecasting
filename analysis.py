"""Comparable paths, paired calendar blocks and subgroup diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd

from metrics import a, b, block, ci, i, load, rm, s, test, v, valid, y, z
from prepare import sites

res = Path("results")
models = ["Persistence", "Ridge", "ExtraTrees", "GRU", "LSTM", "Transformer"]
active = a[:, 1:] > 0.02
val = valid & (b == 1)


def summarize():
    power = []
    groups = []
    intervals = []
    paths = []
    month = (
        pd.Timestamp("2019-01-01") + pd.to_timedelta(i * 15, unit="min")
    ).month.to_numpy()
    clock = (i[:, None] + np.arange(1, 17)) % 96 / 4
    vol = np.zeros(len(i), int)
    for j in sites:
        r = (
            (z["s"] == j)
            & (z["b"] == 0)
            & np.isfinite(z["y"]).all(1)
            & (z["a"][:, 0] > 0.02)
        )
        vol[s == j] = np.digitize(v[s == j], np.percentile(z["v"][r], [33, 67]))
    subgroup = {
        "month": month[:, None],
        "vol": vol[:, None],
        "hour": np.digitize(clock, [10, 12, 14, 16]),
    }
    make = block(test, True)
    ref = make(load("Persistence"), None)
    for name in models + ["ABCD", "ABC", "ABD", "ACD"]:
        p = load(name)
        assert p.shape == active.shape and np.isfinite(p).all()
        err = (p - y[:, 1:]) * 100
        change = np.diff(np.column_stack([np.zeros(len(p)), err]), axis=1)
        for j in sites:
            sel = (s == j) & test
            e = err[sel]
            d = active[sel]
            for h in range(17) if name in models else [0, 1, 2, 4, 8, 16]:
                u = e[d] if h == 0 else e[d[:, h - 1], h - 1]
                power.append(
                    [
                        name,
                        j,
                        h,
                        len(u),
                        np.sqrt(np.mean(u * u)),
                        np.mean(abs(u)),
                        u.mean(),
                        np.percentile(abs(u), 95),
                    ]
                )
            if name not in models:
                continue
            paths.append(
                [
                    name,
                    j,
                    np.abs(change[sel][d]).mean(),
                    100 * np.abs(p[sel].max(1) - y[sel, 1:].max(1)).mean(),
                ]
            )

            def group(k, label, mask):
                temp = e[mask]
                groups.append(
                    [
                        name,
                        j,
                        k,
                        label,
                        len(temp),
                        np.sqrt(np.mean(temp**2)),
                        np.mean(abs(temp)),
                        temp.mean(),
                    ]
                )

            for k, arr in subgroup.items():
                cat = arr[sel]
                for label in np.unique(cat):
                    group(k, str(label), d & (cat == label))
            for cut in [-1, 0.01, 0.02, 0.05]:
                group("cut", str(cut), a[sel, 1:] > cut)
            group("cut", "all16", np.broadcast_to(d.all(1)[:, None], d.shape))
        if name in models:
            for _, l, lo, hi in ci("power", ref, make(p, None)):
                intervals.append([name, l, lo, hi])
    pd.DataFrame(intervals, columns="model days low high".split()).to_csv(
        res / "intervals.csv", index=False
    )
    tab = pd.DataFrame(power, columns="model site h n rmse mae bias p95".split())
    tab.to_csv(res / "power_site.csv", index=False)
    avg = tab.groupby(["model", "h"])[["rmse", "mae", "bias", "p95"]].mean()
    avg.to_csv(res / "power.csv")
    macro = avg.xs(0, level=1).loc[models].copy()
    macro["val"] = [rm(load(k), val) for k in models]
    macro["skill"] = 100 * (1 - macro.rmse / macro.loc["Persistence", "rmse"])
    quality = (
        pd.DataFrame(paths, columns="model site ramp peak".split())
        .groupby("model")[["ramp", "peak"]]
        .mean()
    )
    macro = macro.join(quality)
    macro.to_csv(res / "overview.csv")
    print(macro)
    g = pd.DataFrame(groups, columns="model site group label n rmse mae bias".split())
    g.to_csv(res / "group_site.csv", index=False)
    agg = g.groupby(["model", "group", "label"])
    agg[["rmse", "mae", "bias"]].mean().join(agg.n.sum()).to_csv(res / "groups.csv")
    return macro.val.idxmin()


if __name__ == "__main__":
    summarize()
    from alerts import evaluate

    evaluate("ExtraTrees")
