"""Paired calendar-block intervals for baseline improvements and contrasts."""
import numpy as np
import pandas as pd
from metrics import z, test, a, s, y, v, day, load, i
from prepare import sites

def compare():
    rnd = np.random.default_rng(42)
    ids = (rnd.integers(0,269,(1000,40,1))+np.arange(7)).reshape(1000,-1)[:,:275]
    weights = np.vstack([np.ones(275),*[np.bincount(u,minlength=275) for u in ids]])
    vol = np.zeros(len(s))
    for j in sites:
        mask=(z['s']==j)&(z['b']==0)&np.isfinite(z['y']).all(1)&(z['a'][:,0]>.02)
        vol[s==j]=np.digitize(v[s==j],np.percentile(z['v'][mask],[33,67]))
    hour=((i[:,None]+np.arange(1,17))%96)/4
    clock=np.digitize(hour,[10,12,14,16])
    scores=[((load(k)-y[:,1:])*100)**2 for k in ['Persistence','GRU']]
    keep=test[:,None]&(a[:,1:]>.02)
    stats={}
    for name,mask in [*[(f'hour{k}',clock==k) for k in range(5)],*[(f'vol{k}',vol[:,None]==k) for k in range(3)]]:
        paired=[]
        for j in sites:
            ix=(s==j)&test
            m=(keep&mask)[ix]
            def total(values):
                by_day=np.bincount(day[ix],values,minlength=275)
                return weights@by_day
            n=total(m.sum(1))
            paired.append([np.sqrt(total(np.where(m,err[ix],0).sum(1))/n) for err in scores])
        base,model=np.mean(paired,axis=0)
        stats[name]=base-model
    stats['high_minus_low']=stats['vol2']-stats['vol0']
    stats['midday_minus_morning']=stats['hour2']-stats['hour0']
    pd.DataFrame([[k,u[0],*np.percentile(u[1:],[2.5,97.5])] for k,u in stats.items()],
                 columns=['contrast','gain','low','high']).to_csv('results/group_intervals.csv',index=False)
if __name__=='__main__':
    compare()
