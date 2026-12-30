"""Recompute quality counts and missing-value handling."""
import pandas as pd
import numpy as np
from prepare import sites



def run():
    df=pd.read_csv('data/grid.csv.gz')
    d=df[df.site.isin(sites)]
    fields=[]
    for col in 'g dni ghi temp rh pressure'.split():
        left=d.groupby('site')[col].ffill(limit=2).isna().sum()
        missing=d[col].isna().sum()
        fields.append(dict(field=col,gap=d.gap.sum(),empty=d.loc[~d.gap,col+'_raw'].isna().sum(),
            invalid=d[col+'_invalid'].sum(),missing=missing,forward=missing-left,median=left))
    pd.DataFrame(fields).to_csv('results/field_audit.csv',index=False)
    df.assign(raw_zero=df.p_raw.eq(0),negative=df.p_raw.lt(0),invalid=df.p_invalid,
        zero=df.p.eq(0),empty=df.p_raw.isna() & ~df.gap).groupby('site')[
        ['gap','empty','raw_zero','negative','invalid','zero']].sum().to_csv('results/zero_audit.csv')


if __name__=='__main__':
    run()
