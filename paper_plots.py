"""Paper figures. No joined curves, axes or reference rules. Requires run.py score and eda."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from metrics import z,a,b,y,s,i,test,load,ForecastArchive
from prepare import sites
dest=Path('figures')
dest.mkdir(exist_ok=True)
def read(k):return pd.read_csv('results/'+k+'.csv')
ink='#242320'; blue='#3B5876'; red='#A03A2E'; gray='#9FA9B1'; light='#D2DFEB'
cm=LinearSegmentedColormap.from_list('porcelain',['#F8F6F1','#DFE6E9','#9CB7C8','#517898','#21374D'])
mpl.rcParams.update({'font.family':['Times New Roman','SimSun','Microsoft YaHei'],'font.size':10,'axes.unicode_minus':False,'axes.grid':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':3,'ytick.major.pad':3,'legend.frameon':False,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42,'legend.fontsize':8.5,'axes.titlepad':7})
def panels(titles,ratios=(1,1,1)):
    fig,ax=plt.subplots(1,3,figsize=(9.2,2.62),width_ratios=ratios,layout='constrained')
    for j,t in enumerate(titles):ax[j].set_title('('+chr(97+j)+')  '+t,fontsize=11)
    return ax
def finish(j):
    plt.savefig(dest/f'{j:02}.pdf',metadata={'Creator':'Python / Matplotlib'})
    plt.savefig(dest/f'{j:02}.png',dpi=400)
    plt.close()
def mat(ax,x,rows,cols,digits=1,lo=None,hi=None,div=False):
    x=np.array(x,float)
    if lo is None:lo=np.nanmin(x)
    if hi is None:hi=np.nanmax(x)
    ax.imshow(x,cmap='RdBu_r' if div else cm,vmin=lo,vmax=hi,aspect='auto')
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows)
    for (r,c),v in np.ndenumerate(x):
        if np.isfinite(v):
            dark=abs(v)>.68*hi if div else v>lo+.66*(hi-lo)
            val=f'{v:.{digits}f}'
            if val=='-0.00':val='0.00'
            ax.text(c,r,val,ha='center',va='center',fontsize=8.4,color='white' if dark else ink)
def bars(ax,labels,x,fmt='.2f',color=blue):
    x=np.asarray(x)
    ax.barh(range(len(x)),x,color=color,height=.56)
    ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=[],xlim=(0,x.max()*1.34))
    ax.invert_yaxis()
    for k,u in enumerate(x):ax.text(u+x.max()*.025,k,format(u,fmt),va='center',fontsize=9.7)
def dots(ax,x,y,c=blue,mark='o',name=None):
    ax.scatter(x,y,c=c,s=14,marker=mark,linewidths=0,label=name)
def density(ax,x,y):
    ax.hexbin(x,y,mincnt=1,bins='log',gridsize=46,cmap=cm,linewidths=0)
def corr(x,y):
    ok=np.isfinite(x)&np.isfinite(y)
    return np.corrcoef(x[ok],y[ok])[0,1]
def eda():
    df=pd.read_csv('data/grid.csv.gz',parse_dates=['ts'],usecols=['site','ts','p','g','dni','ghi','temp','rh','pressure']).sort_values(['site','ts'])
    f=df[(df.ts.dt.year==2019)&(df.site!=3)].copy()
    f['slot']=f.ts.dt.hour*4+f.ts.dt.minute//15
    f['month']=f.ts.dt.month
    base=f.groupby(['site','month','slot']).p
    med=base.transform('median').where(base.transform('count')>=10,f.groupby(['site','slot']).p.transform('median'))
    f['e']=f.p-med;f['act']=med>.02
    d=read('daily')
    l,m,r=panels(['七站平均归一化功率（%）','各月同时刻中位数（%）','各小时零功率记录占比（%）'])
    l.bar(np.arange(96)/4,d.high-d.low,bottom=d.low,width=.233,color=light)
    dots(l,np.arange(96)/4,d.mid)
    l.set(xticks=[0,6,12,18,24],xlabel='日内时刻（时）',ylim=(-3,78))
    l.text(d.mid.idxmax()/4,68,f'{d.mid.max():.1f}%',ha='center',color=red)
    pp=f.p.to_numpy().reshape(7,365,96).mean(0)*100
    mo=pd.date_range('2019-01-01',periods=365).month
    data=np.array([np.nanmedian(pp[mo==k],0) for k in range(1,13)])
    m.imshow(data,cmap=cm,aspect='auto',vmin=0,vmax=80)
    m.set(yticks=[0,2,5,8,11],yticklabels=[1,3,6,9,12],xticks=[0,24,48,72,95],xticklabels=[0,6,12,18,24],xlabel='日内时刻（时）')
    for j in range(12):m.text(52,j,round(data[j,52]),color='white' if data[j,51]>45 else ink,ha='center',va='center',fontsize=8)
    active=f[f.act]
    hrs=read('hourly_zero')
    r.bar(hrs.hour,hrs.zero_pct,width=.75,color=blue)
    for k in [0,6,9,13,17,19,23]:
        v=hrs.zero_pct.iloc[k]
        r.text(k,v+3,f'{v:.1f}',ha='center',fontsize=8.8)
    r.set(xticks=[0,6,12,18,23],xlabel='时刻（时）',ylim=(0,102))
    finish(1)
    l,m,r=panels(['自相关系数','历史与未来残差相关','同期残差相关系数'],(1,1.25,1))
    for pos,col in enumerate(['p','e']):
        ar=f[col].to_numpy().reshape(7,-1)
        lag=[1,4,16,48,96,192,288]
        h=np.mean([[corr(v[:-k],v[k:]) for k in lag] for v in ar],0)
        l.bar(np.arange(7)+.36*(pos-.5),h,width=.35,color=[blue,red][pos],label=['原功率','去周期'][pos])
    l.set(xticks=range(7),xticklabels=['¼','1','4','12','24','48','72'],xlabel='滞后（小时）',ylim=(-.55,1.3));l.legend(ncol=2,loc='upper right',columnspacing=.5,handlelength=.8)
    mats=[];same=[]
    lag=[0,1,2,4,8,16,32,48,96];steps=[1,2,4,8,16]
    for _,u in f.groupby('site'):
        e=u.e.to_numpy();act=u.act.to_numpy();w=np.where(act,e,np.nan)
        mats.append([[corr(np.where(act[k:-h],e[:len(e)-k-h],np.nan),w[k+h:]) for h in steps] for k in lag])
        same.append([corr(e[:-k],w[k:]) for k in range(96,1345,96)])
    mat(m,np.mean(mats,0),np.array(lag)*15,np.array(steps)*15,2)
    m.set_xlabel('预测时距（分钟）')
    same=np.array(same)
    for row in same:dots(r,np.arange(1,15),row,'#CAD3D8')
    dots(r,np.arange(1,15),same.mean(0),red)
    r.set(xlabel='间隔（天）',xticks=[1,4,7,10,14]);finish(2)
    l,m,r=panels(['站均秩相关系数','辐照度与归一化功率','气象偏相关系数'],(1.24,1,1.13))
    labs='P G DNI GHI T RH AP'.split()
    x=np.mean([u['p g dni ghi temp rh pressure'.split()].corr(method='spearman') for _,u in active.groupby('site')],0)
    x[np.triu_indices(7,1)]=np.nan
    mat(l,x,labs,labs,2,-1,1,True);l.tick_params(labelsize=8)
    u=active.dropna(subset=['ghi','p'])
    density(m,u.ghi,u.p*100);m.set(xlabel='GHI（W/m²）',ylabel='容量占比（%）')
    mat(r,read('partial').iloc[np.array(steps)-1].values.T,labs[1:],np.array(steps)*15,2,-.08,.08,True)
    r.set_xlabel('时距（分钟）');finish(3)
    l,m,r=panels(['绝对功率变化（百分点）','同期变化密度','单段超越概率（%）'])
    tr=(z['b']==0)&np.isfinite(z['y']).all(1)&(z['a'][:,1:]>.02).all(1)
    changes=[100*np.mean([np.abs(z['y'][tr&(z['s']==j),h]-z['y'][tr&(z['s']==j),0]).mean() for j in sites]) for h in steps]
    bars(l,['15分','30分','60分','120分','240分'],changes)
    ds=[];tails=[]
    for _,u in f.groupby('site'):
        d=u[['ghi','p']].diff()[u.act&u.act.shift(1,fill_value=False)]
        ds.append(d.dropna())
        v=d.p.dropna().values
        tails.append([[100*np.mean(sign*v>=k/100-1e-12) for k in [5,10,15,20,25]] for sign in (1,-1)])
    d=pd.concat(ds);density(m,d.ghi,d.p*100);m.set(xlabel='GHI 差分（W/m²）',ylabel='变化（百分点）')
    mat(r,np.mean(tails,0).T,['5%','10%','15%','20%','25%'],['上升','下降'],2)
    finish(4)
    fig,(l,m)=plt.subplots(1,2,figsize=(9.2,3.03),layout='constrained')
    l.set_title('(a)  各月不同起报时刻的骤降率（%）',fontsize=11)
    m.set_title('(b)  不同波动组的骤降率（%）',fontsize=11)
    risk=read('risk').set_index('month')
    l.imshow(risk,cmap=cm,aspect='auto')
    l.set(yticks=[0,2,5,8,11],yticklabels=[1,3,6,9,12],xticks=range(0,len(risk.columns),4),xticklabels=risk.columns[::4],xlabel='起报时刻（时）')
    for j in range(12):
        k=risk.iloc[j].argmax()
        l.text(k,j,round(risk.iloc[j,k]),ha='center',va='center',fontsize=8,color='white')
    v=read('deciles').iloc[:,1:].mean().values
    m.bar(range(1,11),v,color=[blue]*9+[red],width=.69)
    for j in range(10):m.text(j+1,v[j]+1.1,f'{v[j]:.1f}',ha='center',fontsize=9)
    m.set(xticks=[1,4,7,10],ylim=(0,54),xlabel='波动组（由低到高）')
    finish(5)
def performance():
    labels=['持续性','岭回归','极端树','GRU','LSTM','Transformer']
    models=['Persistence','Ridge','ExtraTrees','GRU','LSTM','Transformer']
    tab=read('power').pivot(index='model',columns='h',values='rmse')
    l,m,r=panels(['历史观测与未来标签','每轮输出16个时刻','对齐10:30至11:30'])
    for j in range(3):
        l.barh(j,24,left=-24+.25*j,height=.46,color=blue)
        l.barh(j,4,left=.25*j,height=.46,color=red)
        dots(m,np.arange(1,17)*.25+.25*j,np.full(16,j))
        dots(r,np.arange(1,17)*.25-.5+.25*j,np.full(16,j),light)
        dots(r,np.arange(2,7)*.25,np.full(5,j),red)
    for ax in [l,m,r]:
        ax.set(yticks=[0,1,2],yticklabels=['10:00','10:15','10:30'],ylim=(2.6,-.6),xlabel='距10:00的小时数')
    r.set_yticklabels(['09:30','09:45','10:00'])
    finish(6)
    l,m,r=panels(['GRU 训练与验证误差','完整训练验证误差（%）','相对持续性改善（百分点）'])
    d=read('GRU')
    d=d[d.trial==d.loc[d.val.idxmin(),'trial']]
    dots(l,d.epoch,d.train,gray,'s','训练')
    dots(l,d.epoch,d.val,red,'o','验证')
    l.legend();l.set(xlabel='训练轮次',ylabel='nRMSE（%）',ylim=(min(d.train.min(),d.val.min())-.35,max(d.train.max(),d.val.max())+.4))
    l.annotate(f'{d.val.min():.2f}',(d.loc[d.val.idxmin(),'epoch'],d.val.min()),xytext=(0,-13),textcoords='offset points',ha='center',color=red)
    mat(m,[read(k).groupby('trial').val.min().values for k in models[3:]],['GRU','LSTM','注意力'],['Ⅰ','Ⅱ','Ⅲ','Ⅳ'],2)
    bars(r,labels[1:],tab.loc['Persistence',0]-tab.loc[models[1:],0])
    finish(7)
    l,m,r=panels(['各时距误差（%）','相对持续性改善（%）','4月1日10时起报'],(1.1,1.1,1))
    u=tab.loc[models,[1,2,4,8,16]].values
    steps=[15,30,60,120,240]
    mat(l,u,labels,steps,1);mat(m,100*(1-u[1:]/u[0]),labels[1:],steps,1)
    for ax in [l,m]:ax.set_xlabel('时距（分钟）')
    ix=np.flatnonzero(test&(s==1)&(i%96==40)&(a[:,1:]>.02).all(1))[0]
    for line,col,marker,txt in [(y[ix,1:],ink,'o','实测'),(load('ExtraTrees')[ix],blue,'s','极端树'),(load('GRU')[ix],red,'^','GRU')]:
        dots(r,np.arange(1,17)*15,100*line,col,marker,txt)
    r.set(xlabel='时距（分钟）',ylabel='容量占比（%）',ylim=(25,90));r.legend(loc='lower center',ncol=2,columnspacing=.4,handletextpad=.1)
    finish(8)
    l,m,r=panels(['GRU 各站误差（%）','目标时段改善率（%）','近期波动与误差（%）'])
    by=read('power_site').query('model=="GRU"').pivot(index='site',columns='h',values='rmse')
    mat(l,by[[1,2,4,8,16]],sites,steps)
    x=read('time_detail').groupby(['model','hour','h']).rmse.mean().unstack()
    mat(m,100*(1-x.loc['GRU']/x.loc['Persistence'])[[1,2,4,8,16]],['<10','10–12','12–14','14–16','≥16'],steps,0)
    for ax in [l,m]:ax.set_xlabel('时距（分钟）')
    vol=read('groups').query('group=="vol"').pivot(index='model',columns='label',values='rmse')
    mat(r,vol.loc[models[1:]],labels[1:],['低','中','高'])
    finish(9)
    l,m,r=panels(['历史长度与误差（%）','移除特征的误差增量','活跃门槛与误差（%）'],(.92,1.33,.95))
    bars(l,['6小时','12小时','24小时'],read('robust').query('seed==42').test,'.3f')
    h=[1,2,4,8,16]
    mat(m,(tab.loc[['ACD','ABD','ABC'],h]-tab.loc['ABCD',h]).T,steps,['近期','同期','气象'],2,-.35,.35,True)
    m.set_ylabel('时距（分钟）')
    bars(r,['全天','1%','2%','5%','全活跃'],read('groups').query('group=="cut" and model=="GRU"').set_index('label').loc[['-1','0.01','0.02','0.05','all16']].rmse)
    finish(10)
    l,m,r=panels(['三轮预测降幅（百分点）','目标时段归一化功率（%）','重叠推送处理示意'])
    ok,stack=ForecastArchive(load('ExtraTrees')).align(2,4,3)
    k=np.flatnonzero(ok&test&(a[:,2:7]>.02).all(1)&((-np.diff(y[:,2:7])).max(1)>=.10))[0]
    bars(l,['最新','前15分','前30分'],(-np.diff(stack[k],axis=1)).max(1)*100)
    for j in range(3):dots(m,np.arange(2,7)*15+j-1,stack[k,j]*100,[red,blue,gray][j],['^','s','D'][j],['最新','前15分','前30分'][j])
    dots(m,np.arange(2,7)*15,y[k,2:7]*100,ink,'o','实测')
    m.set(xticks=[30,45,60,75,90],xlabel='距起报（分钟）');m.legend(ncol=2,fontsize=7.5,handletextpad=.05,columnspacing=.3)
    for j in range(3):
        r.barh(j,60,left=30+15*j,height=.5,color=blue if not j else light)
        r.text(60+15*j,j,['保留','抑制','抑制'][j],ha='center',va='center',color='white' if not j else ink)
    r.set(yticks=[0,1,2],yticklabels=['第1次','第2次','第3次'],xticks=[30,60,90,120],xlabel='距首次起报（分钟）',ylim=(2.6,-.6))
    finish(11)
    l,m,r=panels(['不同召回率下的精确率','窗口 CSI','事件命中率与误报'],(1.05,.95,1.05))
    methods=['latest','mean','weighted','curve','direct']
    names=['最新','均值','加权','均曲线','分类']
    pr=read('pr')
    event=read('events').query('rule=="tuned"').set_index('method').loc[methods]
    mat(l,[[np.interp(u,d.recall,d.precision) for u in [.2,.4,.6,.8]] for d in [pr[pr.method==k] for k in methods]],names,['20%','40%','60%','80%'],2)
    l.set_xlabel('召回率')
    bars(m,names,read('alarm').query('rule=="tuned"').set_index('method').loc[methods].csi,'.3f',color=[blue]*4+[red])
    vals=np.column_stack((event.recall*100,event.per_day))
    for j in range(2):
        for k in range(5):
            v0=vals[k,j]
            r.barh(k,v0/[100,6][j],left=j*1.2,color=light,height=.68)
            r.text(j*1.2+.04,k,f'{v0:.2f}',va='center',fontsize=10)
    r.set(yticks=range(5),yticklabels=names,xticks=[.38,1.57],xticklabels=['命中（%）','误报/站日'],ylim=(4.6,-.6))
    finish(12)
if __name__=='__main__':
    eda()
    performance()
