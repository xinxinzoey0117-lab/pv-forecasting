import unittest

import numpy as np
import pandas as pd

from metrics import ForecastArchive, a, b, load, rm, s, test, valid, y, z
from prepare import out, sites


class TestForecast(unittest.TestCase):
    def test_matched_tree_forecasts(self):
        from trees import MATCHED, X, idx
        from metrics import choose
        self.assertEqual(X.shape[1], 102)
        config = tuple(MATCHED[k] for k in
                       ['n_estimators','max_depth','min_samples_leaf','max_features'])
        log = pd.read_csv("results/trees.csv").query("model=='ExtraTrees'")
        self.assertEqual(str(config),log.loc[log.val.idxmin(),"config"])
        scores = load("direct0.1")
        self.assertEqual(scores.shape,(len(idx),))
        self.assertTrue(((scores>=0) & (scores<=1)).all())
        ok, paths = ForecastArchive(load("ExtraTrees")).align(2,4,3)
        keep = ok & (a[:,2:7]>.02).all(1)
        lab = (-np.diff(y[:,2:7])).max(1)>=.1-1e-12
        alarm = pd.read_csv("results/alarm.csv").query("rule=='tuned'").set_index("method")
        for k,sc in [('latest',(-np.diff(paths[:,0],axis=1)).max(1)),('direct',scores)]:
            tau = choose(sc,lab,keep & (b==2))
            self.assertAlmostEqual(tau, alarm.loc[k,'threshold'])
            self.assertEqual(int((test & keep & lab & (sc>=tau)).sum()),alarm.loc[k,'tp'])

    def test_grid(self):
        self.assertEqual(len(z["cols"]), 70)
        self.assertEqual(
            np.bincount(z["b"][np.isfinite(z["y"]).all(1)]).tolist(),
            [243169, 40208, 20720, 183440],
        )
        self.assertEqual(set(s), set(sites))
        self.assertTrue((z["i"] >= 95).all())
        self.assertEqual((a[test, 1:] > 0.02).sum(), 1387925)

    def test_boundary(self):
        vals = np.array([[0.3, 0.2], [0.3, 0.200001], [0.3, 0.199999]])
        np.testing.assert_array_equal(
            (-np.diff(vals)).ravel() >= 0.1 - 1e-12, [True, False, True]
        )
        with self.assertRaises(ValueError):
            ForecastArchive(y[:, 1:]).align(8, 8, 2)

    def test_alignment(self):
        ok, stack = ForecastArchive(y[:, 1:]).align(2, 4, 3)
        for j in range(3):
            np.testing.assert_allclose(stack[ok, j], y[ok, 2:7])
        mask = test & ok & (a[:, 2:7] > 0.02).all(1)
        self.assertEqual(mask.sum(), 79096)
        self.assertEqual(((-np.diff(y[mask, 2:7])).max(1) >= 0.1 - 1e-12).sum(), 14850)

    def test_prediction(self):
        summary = pd.read_csv("results/overview.csv").set_index("model")
        self.assertEqual(len(summary), 6)
        for k, row in summary.iterrows():
            p = load(k)
            self.assertTrue(np.isfinite(p).all())
            self.assertAlmostEqual(rm(p, test), row.rmse, places=5)
            self.assertAlmostEqual(rm(p, valid & (b == 1)), row.val, places=5)

    def test_alarm(self):
        raw = pd.read_csv("results/alarm_site.csv")
        self.assertTrue((raw.tp + raw.fn == raw.pos).all())
        self.assertTrue((raw.tp + raw.fp + raw.fn + raw.tn == raw.n).all())
        df = pd.read_csv("results/events.csv")
        self.assertTrue((df.total == 4044).all())
        self.assertTrue((df.hits <= df.total).all())
        self.assertTrue((df.early <= df.hits).all())
        self.assertTrue((df.days == 1913).all())

    def test_historical_inputs(self):
        d = pd.read_csv("data/grid.csv.gz", usecols=["site", "ts", "p"]).sort_values(
            ["site", "ts"]
        )
        cols = list(z["cols"])
        x = np.load(out / "X.npy", mmap_mode="r")
        for j in sites:
            u = d.loc[d.site == j, "p"].to_numpy()
            r = np.where(z["s"] == j)[0][::501]
            np.testing.assert_allclose(
                x[r, cols.index("B_l16")], u[z["i"][r] - 16], atol=1e-6
            )
            expected = u[z["i"][r] - 80]
            use = np.isfinite(expected)
            np.testing.assert_allclose(
                x[r[use], cols.index("C_y16")], expected[use], atol=1e-6
            )
