"""Independent quick checks for the published tables, no training cache needed."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def verify():
    root = Path(__file__).resolve().parent

    def read(name):
        return pd.read_csv(root / "results" / f"{name}.csv")

    data = root / "data" / "grid.csv.gz"
    assert (
        hashlib.sha256(data.read_bytes()).hexdigest()
        == "5af91ff7d6c304247f829f4c1d66790ace550c018abaa70d681496858b73afad"
    )
    t = read("audit")
    assert t.raw.sum() == 543072 and t.loc[t.site != 3, "valid"].sum() == 490412
    tab = read("power_site").query("h==0")
    main = read("overview").set_index("model")
    for model, d in main.iterrows():
        g = tab[tab.model == model]
        assert len(g) == 7 and g.n.sum() == 1387925
        np.testing.assert_allclose(
            g[["rmse", "mae", "bias", "p95"]].mean(), d[["rmse", "mae", "bias", "p95"]]
        )
        if model in ["GRU", "LSTM", "Transformer"]:
            np.testing.assert_allclose(read(model).val.min(), d.val, atol=1e-4)
        elif model != "Persistence":
            np.testing.assert_allclose(
                read("trees").query("model==@model").val.min(), d.val
            )

    alarm = read("alarm_site").query('rule=="tuned"')
    event = read("events").query('rule=="tuned"').set_index("method")
    avg = read("alarm").query('rule=="tuned"').set_index("method")
    for k, g in alarm.groupby("method"):
        assert len(g) == 7 and g.n.sum() == 79096 and g.pos.sum() == 14850
        np.testing.assert_allclose(
            (g.tp / (g.tp + g.fn + g.fp)).mean(), avg.loc[k, "csi"]
        )
        ev = event.loc[k]
        np.testing.assert_allclose(ev.hits / 4044, ev.recall)
        np.testing.assert_allclose(ev.fp / 1913, ev.per_day)
    for net in ("GRU","LSTM","Transformer"):
        screen = read(net + "_screen")
        full = read(net)
        assert len(screen) == 21 and full.trial.nunique() == 4
        fields = ["dim","lr","drop","batch","layers","heads","decay"]
        np.testing.assert_allclose(
            screen.loc[screen.val.idxmin(),fields].to_numpy(float),
            full[full.trial==3].iloc[0][fields].to_numpy(float))
    et = read("latest_by_model").query('model=="ExtraTrees"')
    np.testing.assert_allclose(et.csi.mean(),avg.loc["latest","csi"])
    field = read("field_audit")
    assert (field["forward"] + field["median"] == field.missing).all()
    assert (field.gap + field["empty"] + field.invalid == field.missing).all()
    assert read("zero_audit").raw_zero.sum() == 164651
    limits = read("range_check")
    assert limits.restored.sum() == 12
    assert limits.original.tolist() == [0,777,1106,1031,774,9040,1179]
    iqr = read("iqr_check")
    assert iqr.flagged.tolist() == [14439,6534]
    assert iqr.overlap.tolist() == [4080,2156]
    assert iqr.events.eq(5976).all()
    neg = read("negative_audit")
    assert neg[["negative","dark","paired","changed"]].sum().tolist() == [51933,50257,140287,0]
    day = read("daylight").set_index("period")
    assert day.loc["all","observed"] == 244945
    assert day.loc["active","observed"] == read("describe").iloc[0]["count"] == 112265
    assert day.loc["active","zeros"] == 1296
    assert day.loc["all","zeros"] == read("hourly_zero").eval("n*zero_pct/100").sum().round()
    assert read("cleaning_audit").flagged.sum() == 6534
    assert read("cleaning_audit")["drop"].sum() == 2156
    assert read("window_counts").iloc[0].tolist() == [243169,40208,20720,183440,73549,96349]
    assert read("deciles").shape == (7,11)
    assert field.invalid.tolist() == [777,1106,1031,774,9040,1179]
    assert field.forward.tolist() == [605,866,856,606,1577,602]
    assert field["median"].tolist() == [2141,2209,2144,2137,9432,2525]
    assert read("zero_audit").negative.sum() == 77585
    assert len(read("seed_results")) == 12
    for k in range(1, 13):
        for ext in ("png", "pdf"):
            assert (root / "figures" / f"{k:02}.{ext}").stat().st_size > 1000
    print(
        "OK: grid checksum, sample counts, six methods, seeds, alerts, events and 12 figures."
    )


if __name__ == "__main__":
    verify()
