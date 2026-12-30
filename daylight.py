"""Rebuild cleaned columns from raw fields, then summarize 2019 station times."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
LIMITS = dict(p=(-.02,1.05), g=(-10,1500), dni=(-10,1500), ghi=(-10,1500),
              temp=(-55,60), rh=(0,100), pressure=(500,1100))


def rebuild():
    df = pd.read_csv(ROOT/'data/grid.csv.gz', parse_dates=['ts'], float_precision='round_trip')
    times = pd.date_range('2019-01-01', '2020-12-31 23:45', freq='15min')
    keys = pd.MultiIndex.from_product([range(1,9), times], names=['site','ts'])
    grid = df.loc[~df.gap].set_index(['site','ts']).reindex(keys)
    ref = df.set_index(['site','ts']).loc[keys]
    assert grid.gap.isna().equals(ref.gap)
    for col,(lo,hi) in LIMITS.items():
        x = grid[col+'_raw']
        if col == 'p':
            x = x/ref.capacity
        invalid = x.notna() & ~x.between(lo,hi)
        assert invalid.equals(ref[col+'_invalid'])
        clean = x.mask(invalid)
        if col in ('p','g','dni','ghi'):
            clean = clean.clip(lower=0)
        if col == 'g':  # Source grid masks station 3 from August 2019, never modeled.
            clean = clean.mask((keys.get_level_values('site')==3) & (keys.get_level_values('ts')>='2019-08-01'))
        np.testing.assert_allclose(clean,ref[col],rtol=0,atol=1e-12,equal_nan=True)
        grid[col] = clean
    return grid.reset_index()


def summarize(df):
    f = df[(df.site != 3) & (df.ts.dt.year == 2019)].copy()
    slot = f.ts.dt.hour*4+f.ts.dt.minute//15
    group = f.groupby([f.site,f.ts.dt.month,slot]).p
    typical = group.transform('median').where(group.transform('count')>=10,
                                              f.groupby([f.site,slot]).p.transform('median'))
    active = typical.gt(.02)
    rows = []
    for name, mask in [('all',typical.notna()),('active',active),('other',~active)]:
        p = f.p[mask]
        rows.append(dict(period=name, slots=len(p), observed=p.count(), zeros=p.eq(0).sum(),
                         zero_pct=p.eq(0).sum()/p.count()*100,mean=p.mean(),median=p.median()))
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT/'results/daylight.csv',index=False)
    print(tab.to_string(index=False))
    valid = f.dropna(subset=['p'])
    hrs = valid.groupby(valid.ts.dt.hour).p.agg(['count',lambda x: x.eq(0).mean()*100])
    hrs.columns=['n','zero_pct']
    hrs.to_csv(ROOT/'results/hourly_zero.csv',index_label='hour')
    print(hrs.zero_pct.round(1).tolist())
    for month in (1,7):
        q = f[f.ts.dt.month==month].groupby(['site',slot]).p.median()
        print(month, q.gt(.02).groupby(level=0).sum().mean()/4)
    z = np.load(ROOT/'out/sample.npz')
    train = (z['b']==0)&np.isfinite(z['y']).all(1)
    a = z['a']>.02
    complete = np.isfinite(z['y']).all(1)
    windows = dict(train=train.sum(), validation=((z['b']==1)&complete).sum(),
                   calibration=((z['b']==2)&complete).sum(), holdout=((z['b']==3)&complete).sum(),
                   fig5a=(train & a[:,1:].all(1)).sum(),
                   fig6ab=(train & a[:,0] & a[:,2:7].all(1)).sum())
    pd.DataFrame([windows]).to_csv(ROOT/'results/window_counts.csv', index=False)
    print(windows)


if __name__ == '__main__':
    summarize(rebuild())

