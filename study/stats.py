"""以种子为单位汇总；交叉交换按独立的相邻配对块重采样。"""
import csv,json,itertools
import numpy as np
from src.analyze import table
from src.run import write
from .run import ROOT,config

OUT=ROOT/'analysis'
PAIRS=['DE','FG','FD','FC','FA','FB']


def read(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))


def describe(x):
    return dict(mean=np.mean(x),sd=np.std(x,ddof=1),median=np.median(x))


def paired(x,larger=False,block=False):
    c=config('formal')
    v=np.asarray(x)
    assert len(v)==8
    vals=v.reshape(4,2).mean(1) if block else v
    ix=np.random.default_rng(c.bootstrap_seed).integers(len(vals),size=(c.bootstrap,len(vals)))
    lo,hi=np.percentile(vals[ix].mean(1),[2.5,97.5])
    return dict(**describe(v),wins=int(((v>0) if larger else (v<0)).sum()),ties=int((v==0).sum()),
                low=lo,high=hi,blocks=len(vals))


def main():
    c=config('formal')
    info=[]
    for s in c.seeds:
        rows=[json.loads((OUT/f'{s}-{g}.json').read_text()) for g in c.groups]
        for a in ['initial','pre']:assert len({r[a] for r in rows})==1
        info.extend(rows)
    data=[r['final'] for r in info]
    assert sum(r['steps'] for r in data)==840000
    table(OUT/'final.csv',data)
    for key in ['trajectory','policy','branches']:
        table(OUT/(key+'.csv'),[v for r in info for v in r[key]])
    mask=['changed','rollback','adaptive','uniform','positive','conflict','relaxed','rollback_rate',
          'adaptive_rate','positive_rate']
    def get(g,v):
        return np.array([r[v] for r in data if r['group']==g],float)
    summary=[]; comparisons=[]; raw=[]
    for v in list(data[0])[2:]:
        for g in c.groups:
            if g in 'ABC' and v in mask:continue
            x=get(g,v)
            if np.isfinite(x).all():summary.append(dict(group=g,metric=v,**describe(x)))
        for a,b in PAIRS:
            if b in 'ABC' and v in mask:continue
            d=get(a,v)-get(b,v)
            if np.isfinite(d).all():
                hi=v in ['accept','kept','agree','common_agree','kept_agree','eff','positive_rate','positive','adaptive_rate','adaptive','uniform','changed']
                comparisons.append(dict(pair=a+'-'+b,metric=v,**paired(d,hi)))
                raw.extend(dict(pair=a+'-'+b,metric=v,seed=s,diff=y) for s,y in zip(c.seeds,d))
    table(OUT/'stats.csv',summary)
    table(OUT/'paired.csv',comparisons)
    table(OUT/'differences.csv',raw)
    for g in c.groups:
        print(g,[(r['metric'],round(r['mean'],6),round(r['sd'],6)) for r in summary
                if r['group']==g and r['metric'] in ['l2','pde','seconds','kept']])
    print('MAIN_STATS_OK',flush=True)


def exchange():
    c=config('formal')
    rows=read('swap_expectation')
    summary=[]; diff=[]; raw=[]
    for g,mode in itertools.product('DF',['same','cross']):
        for metric in list(rows[0])[9:]:
            values=[]
            for version in c.versions:
                x=[]
                for seed in c.seeds:
                    sub=[float(r[metric]) for r in rows if r['group']==g and r['mode']==mode
                         and int(r['seed'])==seed and int(r['version'])==version]
                    assert len(sub)==3
                    x.append(np.mean(sub))
                    raw.append(dict(group=g,mode=mode,version=version,metric=metric,seed=seed,value=x[-1]))
                values.append(np.asarray(x))
                summary.append(dict(group=g,mode=mode,version=version,metric=metric,**describe(x)))
            for a,b in [(2,0),(1,0),(2,1)]:
                diff.append(dict(group=g,mode=mode,metric=metric,contrast=f'{c.versions[a]}-{c.versions[b]}',
                            **paired(values[a]-values[b],True,mode=='cross')))
    table(OUT/'swap_stats.csv',summary)
    table(OUT/'swap_differences.csv',diff)
    table(OUT/'swap_seed.csv',raw)
    print('SWAP_STATS_OK')


if __name__=='__main__':
    main()
    exchange()
