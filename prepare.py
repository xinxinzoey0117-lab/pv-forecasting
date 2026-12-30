import hashlib
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "2"
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw
from sklearn.preprocessing import StandardScaler

out = Path("out")
out.mkdir(exist_ok=True)
sites = [1, 2, 4, 5, 6, 7, 8]


def prepare():
    path = Path("data/grid.csv.gz")
    try:
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "5af91ff7d6c304247f829f4c1d66790ace550c018abaa70d681496858b73afad"
        ):
            raise ValueError("Unexpected grid version")
    except FileNotFoundError as e:
        raise FileNotFoundError("Place grid.csv.gz in data/") from e
    met = "g dni ghi temp rh pressure".split()
    df = pd.read_csv(
        path,
        usecols=["site", "ts", "capacity", "p"] + met,
        parse_dates=["ts"],
        float_precision="round_trip",
    )
    parts = []
    for s, d in df.groupby("site"):
        d = d.sort_values("ts").reset_index(drop=True)
        if (
            not pd.DatetimeIndex(d.ts).equals(
                pd.date_range("2019-01-01", periods=70176, freq="15min")
            )
            or d.capacity.nunique() != 1
            or not d.capacity.gt(0).all()
        ):
            raise ValueError(f"Invalid grid or capacity at {s}")
        if s == 3:
            continue
        t = d.ts
        p = d.p
        slot = d.index.to_numpy() % 96
        tr = t.dt.year == 2019
        base = p.where(tr).groupby([t.dt.month, slot])
        med = base.transform("median").where(
            base.transform("count") >= 10, p.where(tr).groupby(slot).transform("median")
        )
        b = np.searchsorted(
            pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01", "2021-01-01"]),
            t,
            side="right",
        )
        ok = p.rolling(96).count().eq(96) & (np.roll(b, -16) == b)
        i = np.flatnonzero(ok)

        def future(x):
            return sw(np.asarray(x), 17)[i]

        y = future(p)
        a = future(med)
        X = {
            "A_p": p,
            "A_sin": np.sin(slot * np.pi / 48),
            "A_cos": np.cos(slot * np.pi / 48),
        }
        for j in sites:
            X["A_" + str(j)] = float(j == s)
        for f in [np.sin, np.cos]:
            X["A_" + f.__name__ + "year"] = f(
                2 * np.pi * (t.dt.dayofyear - 1) / (365 + t.dt.is_leap_year.astype(int))
            )
        for k in (1, 2, 3, 4, 8, 12, 16):
            X[f"B_l{k}"] = p.shift(k)
        for k in (4, 16, 96):
            r = p.rolling(k)
            X[f"B_avg{k}"] = r.mean()
            X[f"B_sd{k}"] = r.std()
            X[f"B_range{k}"] = r.max() - r.min()
        X["B_drop"] = -p.diff().rolling(4).min()
        for k in (1, 4, 8, 12, 16):
            X[f"C_y{k}"] = p.shift(96 - k)
            X[f"C_week{k}"] = pd.concat(
                [p.shift(96 * j - k) for j in range(1, 8)], axis=1
            ).median(axis=1)
        for col in met:
            x = d[col]
            u = x.ffill(limit=2).fillna(x[tr].median())
            X["D_" + col] = u
            X["D_l4" + col] = u.shift(4)
            X["D_na" + col] = x.isna().astype(float)
            if col in ["g", "ghi", "dni"]:
                X["D_sd" + col] = u.rolling(4).std()
        x = pd.DataFrame(X).iloc[i].copy()
        for c in x.filter(regex="^C_"):
            x[c + "_na"] = x[c].isna().astype(float)
        x = x.fillna(x.loc[b[i] == 0].median()).astype("float32")
        parts.append(
            (
                x,
                y,
                a,
                b[i],
                i,
                np.full(len(i), s),
                p.diff().pow(2).rolling(4).mean().pow(0.5).values[i],
            )
        )
    x, y, a, b, i, s, v = map(np.concatenate, zip(*parts))
    np.savez(
        out / "sample",
        y=y,
        a=a,
        b=b,
        i=i,
        s=s,
        v=v,
        cols=parts[0][0].columns.to_numpy(str),
    )
    np.save(out / "X", x)
    print(x.shape, np.bincount(b), np.bincount(b[np.isfinite(y).all(1)]))


def data_seq(z):
    cols = ["p", "g", "ghi", "dni", "temp", "rh", "pressure"]
    df = pd.read_csv(
        Path(".") / "data/grid.csv.gz",
        usecols=["site", "ts"] + cols,
        parse_dates=["ts"],
        float_precision="round_trip",
    )
    rows = []
    for s in sites:
        d = df[df.site == s].sort_values("ts").reset_index(drop=True)
        assert d.ts.equals(
            pd.Series(pd.date_range("2019-01-01", periods=70176, freq="15min"))
        )
        tr = d.ts.dt.year == 2019
        raw = d[cols]
        u = raw.ffill(limit=2).fillna(raw[tr].median())
        phase = (np.arange(len(u)) % 96) * np.pi / 48
        a = np.column_stack(
            [
                u,
                raw.isna(),
                u[["p", "ghi"]].diff().fillna(0),
                np.sin(phase),
                np.cos(phase),
            ]
        )
        rows.append(
            StandardScaler().fit(a[tr]).transform(a).clip(-8, 8).astype("float32")
        )
    ends = np.searchsorted(sites, z["s"]) * 70176 + z["i"]
    assert z["i"].min() >= 95
    return np.concatenate(rows), ends


if __name__ == "__main__":
    prepare()
