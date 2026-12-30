"""Align forecast vintages, tune on March, score windows and distinct drops."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from metrics import (
    ForecastArchive,
    a,
    b,
    block,
    choose,
    ci,
    counts,
    day,
    i,
    load,
    ratios,
    s,
    test,
    y,
)
from prepare import sites

res = Path("results")


class EventBook:
    """Store eligible starts by site, match each at most once per policy."""

    def __init__(self, m):
        self.rows = np.flatnonzero(m)
        self.days = len(np.unique(s[m] * 1000 + day[m]))
        self.events = set()
        grid = pd.read_csv("data/grid.csv.gz", usecols=["site", "ts", "p"]).sort_values(
            ["site", "ts"]
        )
        for j in sites:
            diff = -np.diff(grid.loc[grid.site == j, "p"].to_numpy())
            hit = diff >= 0.1 - 1e-12
            starts = np.flatnonzero(
                hit & ~np.roll(hit, 1) & np.isfinite(np.roll(diff, 1))
            )
            cover = np.unique(i[m & (s == j), None] + np.arange(2, 6))
            self.events.update((j, int(u)) for u in np.intersect1d(starts, cover))

    def match(self, alarm):
        remaining = self.events.copy()
        times = []
        fp = skip = 0
        last = {}
        for r in self.rows[alarm[self.rows]]:
            j = int(s[r])
            t = int(i[r])
            if t + 2 < last.get(j, -1):
                skip += 1
                continue
            last[j] = t + 6
            for u in range(t + 2, t + 6):
                if (j, u) in remaining:
                    remaining.remove((j, u))
                    times.append((u - t) * 15)
                    break
            else:
                fp += 1
        return dict(
            total=len(self.events),
            hits=len(times),
            recall=len(times) / len(self.events),
            fp=fp,
            days=self.days,
            per_day=fp / self.days,
            early=sum(t >= 60 for t in times),
            median=np.median(times) if times else np.nan,
            suppressed=skip,
        )


def evaluate(winner):
    scores = []
    event = []
    curves = []
    bounds = []
    sens = []
    archive = ForecastArchive(load(winner))
    ok, paths = archive.align(2, 4, 3)
    keep = ok & (a[:, 2:7] > 0.02).all(1)
    valid_m = keep & (b == 2)
    m = keep & test
    dev = EventBook(valid_m)
    hold = EventBook(m)
    truth = (-np.diff(y[:, 2:7])).max(1) >= 0.1 - 1e-12
    drops = (-np.diff(paths, axis=2)).max(2)
    options = dict(
        latest=drops[:, 0],
        mean=drops.mean(1),
        weighted=np.average(drops, axis=1, weights=[1, 0.7, 0.49]),
        curve=(-np.diff(paths.mean(1))).max(1),
        direct=load("direct0.1"),
    )

    def stats(score, lab, use, tau):
        rows = []
        for j in sites:
            sel = use & (s == j)
            v = score[sel]
            t = lab[sel]
            tp, fp, fn, tn = counts(t, v >= tau)
            csi, prec, rec = ratios(np.array([tp, fp, fn, tn]))
            rows.append(
                dict(
                    site=j,
                    n=len(t),
                    pos=t.sum(),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    csi=csi,
                    precision=prec,
                    recall=rec,
                    f1=2 * tp / (2 * tp + fp + fn),
                    auc=roc_auc_score(t, v),
                    ap=average_precision_score(t, v),
                )
            )
        return pd.DataFrame(rows)

    make = block(m)
    for method, score in options.items():
        cut = choose(score, truth, valid_m)
        pred = score >= cut
        if method == "latest":
            budget = dev.match(pred)["fp"]
            base = make(pred, truth)
        candidates = np.unique(
            np.r_[np.percentile(score[valid_m], range(101)), cut, np.inf]
        )
        feasible = []
        for tau in candidates:
            r = dev.match(score >= tau)
            if r["fp"] <= budget:
                feasible.append((r["hits"], -r["fp"], tau))
        settings = dict(tuned=cut, budget=max(feasible)[2])
        if method != "direct":
            settings["fixed"] = 0.1 - 1e-12
        for rule, tau in settings.items():
            scores.append(
                stats(score, truth, m, tau).assign(
                    method=method, rule=rule, threshold=tau
                )
            )
            event.append(
                dict(
                    method=method, rule=rule, threshold=tau, **hold.match(score >= tau)
                )
            )
        for _, l, lo, hi in ci("alarm", make(pred, truth), base):
            bounds.append([method, l, lo, hi])
        grid = np.linspace(0, 1, 201)
        lines = []
        for j in sites:
            sel = m & (s == j)
            pr, rc, _ = precision_recall_curve(truth[sel], score[sel])
            lines.append(np.interp(grid, rc[::-1], pr[::-1]))
        curves.extend(zip([method] * len(grid), grid, np.mean(lines, axis=0)))
    for L, W, K, delta in (
        [(2, 4, k, 0.1) for k in (1, 3, 5)]
        + [(2, 4, 3, d) for d in (0.05, 0.15)]
        + [(l, 4, 3, 0.1) for l in (1, 4, 8)]
        + [(2, w, 3, 0.1) for w in (2, 8)]
    ):
        eligible, u = archive.align(L, W, K)
        eligible &= (a[:, L : L + W + 1] > 0.02).all(1)
        if (L, W, delta) == (2, 4, 0.1):
            eligible &= archive.align(2, 4, 5)[0]
        label = (-np.diff(y[:, L : L + W + 1])).max(1) >= delta - 1e-12
        score = (-np.diff(u, axis=2)).max(2).mean(1)
        for method, sc in [("mean", score)] + (
            [("direct", load(f"direct{delta}"))] if (L, W, K) == (2, 4, 3) else []
        ):
            tau = choose(sc, label, eligible & (b == 2))
            g = stats(sc, label, eligible & test, tau)
            sens.append(
                dict(
                    method=method,
                    L=L,
                    W=W,
                    K=K,
                    delta=delta,
                    n=g.n.sum(),
                    pos=g.pos.sum(),
                    **g[["csi", "precision", "recall", "f1", "auc", "ap"]]
                    .mean()
                    .to_dict(),
                )
            )
    combined = pd.concat(scores)
    combined.to_csv(res / "alarm_site.csv", index=False)
    g = combined.groupby(["method", "rule"])
    g[["threshold", "precision", "recall", "csi", "f1", "auc", "ap"]].mean().join(
        g[["n", "pos", "tp", "fp", "fn"]].sum()
    ).to_csv(res / "alarm.csv")
    pd.DataFrame(event).to_csv(res / "events.csv", index=False)
    pd.DataFrame(curves, columns=["method", "recall", "precision"]).to_csv(
        res / "pr.csv", index=False
    )
    pd.DataFrame(bounds, columns=["method", "days", "low", "high"]).to_csv(
        res / "alarm_ci.csv", index=False
    )
    pd.DataFrame(sens).to_csv(res / "sensitivity.csv", index=False)
