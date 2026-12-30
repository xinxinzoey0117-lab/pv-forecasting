import numpy as np

from prepare import out, sites

z = dict(np.load(out / "sample.npz"))
q = z["b"] > 0
y, a, b, i, s, v = [z[k][q] for k in "yabisv"]
valid = np.isfinite(y).all(1)
test = (b == 3) & valid
day = i // 96 - 456


def load(k):
    return np.load(out / (k + ".npy"))


def macro(mask, x):
    return np.mean([np.sqrt(np.mean(x[mask & (s == j)] ** 2)) for j in sites]) * 100


def rm(p, m, h=None):
    err = p - y[:, 1:]
    if h:
        return macro(m & (a[:, h] > 0.02), err[:, h - 1])
    return (
        np.mean(
            [
                np.sqrt(np.mean(err[m & (s == j)][a[m & (s == j), 1:] > 0.02] ** 2))
                for j in sites
            ]
        )
        * 100
    )


def counts(y0, p):
    return np.array(
        [(p & y0).sum(), (p & ~y0).sum(), (~p & y0).sum(), (~p & ~y0).sum()]
    )


def ratios(c):
    t, f, n, _ = np.moveaxis(c, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([t / (t + f + n), t / (t + f), t / (t + n)], -1)


class ForecastArchive:
    def __init__(self, p):
        self.paths = np.column_stack([y[:, 0], p])

    def align(self, L, W, K):
        if L < 1 or W < 1 or K < 1 or L + W + K - 1 > 16:
            raise ValueError("Invalid forecast horizon")
        ok = valid.copy()
        paths = []
        for j in range(K):
            ok &= (
                (np.roll(i, j) == i - j)
                & (np.roll(s, j) == s)
                & (np.roll(b, j) == b)
                & np.roll(valid, j)
            )
            paths.append(np.roll(self.paths[:, L + j : L + j + W + 1], j, axis=0))
        return ok, np.stack(paths, axis=1)


def choose(score, label, mask):
    subsets = []
    grid = np.unique(np.percentile(score[mask], np.arange(101)))
    for j in sites:
        t = mask & (s == j)
        u = score[t & label]
        w = score[t & ~label]
        tp = len(u) - np.searchsorted(np.sort(u), grid)
        fp = len(w) - np.searchsorted(np.sort(w), grid)
        subsets.append(ratios(np.stack([tp, fp, len(u) - tp, len(w) - fp], 1)))
    valid_count = np.isfinite(subsets).sum(0)
    avg = np.nansum(subsets, 0) / np.maximum(1, valid_count)
    return grid[np.lexsort((grid, np.nan_to_num(avg[:, 1]), avg[:, 0]))[-1]]


def block(m, power_mode=False):
    ix = (s[m] - 1 - (s[m] > 3)) * 275 + day[m]

    def accum(arr):
        return np.bincount(ix, weights=arr, minlength=7 * 275).reshape(7, 275)

    def make(u, w):
        if power_mode:
            return np.stack(
                [
                    accum((((u[m] - y[m, 1:]) ** 2) * (a[m, 1:] > 0.02)).sum(1)),
                    accum((a[m, 1:] > 0.02).sum(1)),
                ],
                -1,
            )
        return np.stack(
            [accum(z) for z in (w[m] & u[m], w[m] & ~u[m], ~w[m] & u[m])], -1
        )

    return make


def ci(task, x1, x2):
    rng = np.random.default_rng(42)
    for length in [1, 7, 14]:
        ids = (
            rng.integers(0, 276 - length, (1000, int(np.ceil(275 / length)), 1))
            + np.arange(length)
        ).reshape(1000, -1)[:, :275]
        weight = np.array([np.bincount(r, minlength=275) for r in ids])

        def stat(x):
            u = weight @ x.transpose(1, 0, 2).reshape(275, -1)
            u = u.reshape(1000, 7, -1)
            return (
                100 * np.sqrt(u[:, :, 0] / u[:, :, 1])
                if task == "power"
                else u[:, :, 0] / u.sum(2)
            ).mean(1)

        yield task, length, *np.percentile(stat(x1) - stat(x2), [2.5, 97.5])
