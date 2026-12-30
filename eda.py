"""Quality audit and training-period descriptions only."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw

from analysis import res
from metrics import z
from prepare import sites


def audit(df):
    rows = []
    gaps = []
    match = []
    for j, d in df.groupby("site"):
        assert len(d) == 70176 and not d.ts.duplicated().any()
        assert d.ts.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        raw = d.p_raw / d.capacity
        np.testing.assert_allclose(
            raw.where(raw.between(-0.02, 1.05)).clip(lower=0), d.p, equal_nan=True
        )
        p = d.p.to_numpy().reshape(-1, 96)
        gaps.append(np.isfinite(p).mean(1))
        good = np.isfinite(p).all(1) & (p.max(1) > 0.15)
        u = p[:365][good[:365]]
        w = p[365:][good[365:]]
        corr = np.corrcoef(np.diff(np.vstack([w, u])))[: len(w), len(w) :]
        ref = u[corr.argmax(1)]
        scale = (ref * w).sum(1) / (ref**2).sum(1)
        err = abs(w - scale[:, None] * ref).max(1)
        count = ((corr.max(1) > 0.99999) & (err < 0.0001)).sum()
        match.append(err)
        rows.append(
            [
                j,
                d.capacity.iloc[0],
                (~d.gap).sum(),
                d.gap.sum(),
                d.p.count(),
                count,
                len(w),
            ]
        )
    tab = pd.DataFrame(
        rows, columns="site capacity raw gaps valid matches eligible".split()
    )
    assert tab.raw.sum() == 543072 and tab.matches.sum() == 171
    tab.to_csv(res / "audit.csv", index=False)


def main():
    df = pd.read_csv(
        "data/grid.csv.gz", parse_dates=["ts"], float_precision="round_trip"
    ).sort_values(["site", "ts"])
    audit(df)
    f = df[(df.ts.dt.year == 2019) & (df.site != 3)].copy()
    f["slot"] = f.ts.dt.hour * 4 + f.ts.dt.minute // 15
    f["month"] = f.ts.dt.month
    base = f.groupby(["site", "month", "slot"]).p
    med = base.transform("median").where(
        base.transform("count") >= 10, f.groupby(["site", "slot"]).p.transform("median")
    )
    f["e"] = f.p - med
    f["active"] = med > 0.02
    f["vol"] = f.groupby("site").p.transform(
        lambda v: v.diff().pow(2).rolling(4).mean().pow(0.5)
    )
    cols = "p g dni ghi temp rh pressure".split()
    active = f[f.active]
    desc = active[cols + ["vol"]].describe().T
    desc["missing"] = 1 - desc["count"] / len(active)
    desc.to_csv(res / "describe.csv")
    p = f.p.to_numpy().reshape(7, 365, 96) * 100
    mean = p.mean(0)
    low, mid, high = np.nanpercentile(mean, [25, 50, 75], axis=0)
    pd.DataFrame(dict(low=low, mid=mid, high=high, n=np.isfinite(mean).sum(0))).to_csv(
        res / "daily.csv", index=False
    )
    partial = []
    for site, d in f.groupby("site"):
        ac = d.active.to_numpy()
        # Residualize current weather and future power against additive calendar effects and current output.
        design = np.column_stack(
            [
                np.ones(len(d)),
                d.p,
                pd.get_dummies(d.month, drop_first=True),
                pd.get_dummies(d.slot, drop_first=True),
            ]
        ).astype(float)
        w = d[cols[1:]].to_numpy()
        vals = []
        for h in range(1, 17):
            u = np.column_stack([w[:-h], d.p.to_numpy()[h:]])
            pick = (
                ac[:-h]
                & ac[h:]
                & np.isfinite(u).all(1)
                & np.isfinite(design[:-h]).all(1)
            )
            X = design[:-h][pick]
            Y = u[pick]
            residual = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
            vals.append(np.corrcoef(residual.T)[:-1, -1])
        partial.append(vals)
    pd.DataFrame(np.mean(partial, 0), columns=cols[1:]).to_csv(
        res / "partial.csv", index=False
    )
    extra(f)


def extra(f):
    tr = (z["b"] == 0) & np.isfinite(z["y"]).all(1)
    y0 = z["y"]
    a0 = z["a"]
    s0 = z["s"]
    full = tr & (a0[:, 1:] > 0.02).all(1)
    assert full.sum() == 73549
    mask = tr & (a0[:, 2:7] > 0.02).all(1) & (a0[:, 0] > 0.02)
    assert mask.sum() == 96349
    label = (-np.diff(y0[:, 2:7])).max(1) >= 0.1 - 1e-12
    dates = pd.Timestamp("2019-01-01") + pd.to_timedelta(z["i"] * 15, unit="min")
    w = pd.DataFrame(dict(site=s0, h=dates.hour, month=dates.month, yes=label))[mask]
    risk = (
        w.groupby(["site", "month", "h"])
        .yes.mean()
        .groupby(["month", "h"])
        .mean()
        .unstack()
        * 100
    )
    risk.to_csv(res / "risk.csv")
    rates = []
    for j, d in f.groupby("site"):
        v0 = z["v"]
        bins = np.percentile(
            v0[tr & (s0 == j) & (a0[:, 0] > 0.02)], np.arange(10, 100, 10)
        )
        group = np.digitize(v0, bins)
        vals = [label[mask & (s0 == j) & (group == k)].mean() * 100 for k in range(10)]
        rates.append(vals)
    pd.DataFrame(np.array(rates), index=sites).to_csv(res / "deciles.csv")


if __name__ == "__main__":
    main()
