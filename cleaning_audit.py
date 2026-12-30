"""Run python cleaning_audit.py from the repository. Diagnostic only."""
from pathlib import Path
import numpy as np
import pandas as pd


def audit():
    root = Path(__file__).resolve().parent
    df = pd.read_csv(root / "data/grid.csv.gz", parse_dates=["ts"])
    s = df.loc[df.site == 3]
    print(s.loc[s.gap, "ts"].dt.normalize().nunique(), "missing days")
    p = s.p.to_numpy().reshape(-1, 96)
    good = np.isfinite(p).all(1) & (p.max(1) > .15)
    u, w = p[:365][good[:365]], p[365:][good[365:]]
    c = np.corrcoef(np.diff(np.vstack([w, u])))[:len(w), len(w):]
    ref = u[c.argmax(1)]
    scale = (ref*w).sum(1)/(ref**2).sum(1)
    print(len(w), c.max(1).min(), abs(w-scale[:,None]*ref).max(), scale.min(), scale.max())
    v = df.loc[df.site != 3].copy()
    print((v.p_raw/v.capacity).agg(['min','max']))
    print(v.loc[v.p_raw.lt(0)].groupby('site').p.agg(['min','max','size']))
    rows = []
    for site, part in v.groupby('site'):
        part = part.sort_values('ts')
        raw = part.p_raw / part.capacity
        neg = raw.lt(0)
        if not neg.any():
            continue
        valid = part.g.notna() & neg
        before = -raw.diff() >= .10-1e-12
        after = -part.p.diff() >= .10-1e-12
        rows.append(dict(site=site, negative=neg.sum(), irradiance_valid=valid.sum(),
                         low=(valid & part.g.le(10)).sum(), dark=(valid & part.g.eq(0)).sum(),
                         night=(neg & ((part.ts.dt.hour>=20)|(part.ts.dt.hour<6))).sum(),
                         paired=raw.diff().notna().sum(), changed=(before!=after).sum()))
    counts = pd.DataFrame(rows)
    counts.to_csv(root/'results/negative_audit.csv',index=False)
    print(counts.to_string(index=False))
    for col in ['g','dni','ghi','rh']:
        x = v[col+'_raw']
        print(col, x.min(), x.max(), x.lt(-10).sum(), x.gt(1500).sum())
    t = v[v.ts.dt.year == 2019].copy()
    t['change'] = t.groupby('site').p.diff()
    g = t.groupby(['site', t.ts.dt.month, t.ts.dt.hour]).change
    lo, hi = [g.transform('quantile', q) for q in (.25,.75)]
    width = hi-lo
    sel = width.gt(0) & t.change.notna()
    checks = []
    for k in (1.5, 3.0):
        flag = sel & ~t.change.between(lo-k*width, hi+k*width)
        event = sel & (t.change <= -.1+1e-12)
        checks.append(dict(k=k, eligible=sel.sum(), flagged=flag.sum(),
                           pct=100*flag.sum()/sel.sum(), events=event.sum(),
                           overlap=(flag & event).sum(), share=100*(flag & event).sum()/event.sum()))
    checks = pd.DataFrame(checks)
    checks.to_csv(root/'results/iqr_check.csv',index=False)
    print(checks)
    from daylight import LIMITS
    bounds = []
    for name,(lower,upper) in LIMITS.items():
        x=v[name+'_raw']
        if name=='p':
            x=x/v.capacity
        extra=.1*(upper-lower)
        original=x.notna() & ~x.between(lower,upper)
        code=x.eq(-99) | (x.eq(0) if name=='pressure' else False)
        wide=original if name=='rh' else code | (x.notna() & ~x.between(lower-extra,upper+extra))
        bounds.append(dict(field=name,code=code.sum(),original=original.sum(),wide=wide.sum(),restored=(original & ~wide).sum(),n=x.count()))
    bounds=pd.DataFrame(bounds)
    print(bounds)
    bounds.to_csv(root/'results/range_check.csv',index=False)
    out = pd.DataFrame(dict(site=t.site, eligible=sel, flagged=flag,
                            drop=flag & (t.change <= -.1+1e-12)))
    result = out.groupby('site').sum()
    print(result.sum())
    result.to_csv(root/'results/cleaning_audit.csv')


if __name__ == '__main__':
    audit()

