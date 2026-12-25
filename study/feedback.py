"""补充逐种子在线验证相关性与同一父模型的成对比较，不把轮次当成独立样本。"""
import json
import numpy as np
from scipy.stats import spearmanr,pearsonr
from src.analyze import table
from .pilot import read
from .run import ROOT


def compute(prec):
    dest=ROOT/('diagnosis-'+prec)
    old=ROOT.parent/('pilot-'+prec)
    levels=[];pairs=[];out=[];reject=[];roll=[]
    for s in [2026,2027,2028]:
        for g in 'DE':
            d=old/str(s)/g
            for k in range(1,11):
                r=json.loads((d/f'{k:03}.json').read_text())
                p=r['parent']
                rr=[v for v in read(dest/'branches.csv') if v['seed']==str(s) and v['group']==g and int(v['k'])==k]
                assert len(rr)==2
                for record in rr:
                    arm=record['branch']
                    v=r['branches'][arm]['val']
                    levels.append(dict(seed=s,group=g,k=k,arm=arm,**{m:v[m] for m in ['J','f','ic','bc']},
                                   l2=float(record['l2'])))
                    pairs.append(dict(seed=s,group=g,k=k,arm=arm,**{m:v[m]-p[m] for m in ['J','f','ic','bc']},
                                   l2=float(record['dl2'])))
                if r['chosen']=='P':
                    roll.append(dict(seed=s,group=g,k=k,**{m:int(any(int(v[m]) for v in rr))
                            for m in ('J_fail','ic_fail','bc_fail','other')},
                            lost_steps=sum(v['steps'] for v in r['branches'].values()),
                            lost_seconds=sum(v['train_s'] for v in r['branches'].values())))
                if r['reward']>0 and r['chosen']!='A':
                    a=r['action']
                    nxt=json.loads((d/f'{k+1:03}.json').read_text()) if k<10 else None
                    b=r['before']['prob'][a]
                    reject.append(dict(seed=s,group=g,k=k,alpha=r['alpha'],reward=r['reward'],
                              before=b,updated=r['after']['prob'][a],next_p=nxt['before']['prob'][a] if nxt else None,
                              next_change=nxt['before']['prob'][a]-b if nxt else None,
                              repeated=int(nxt['action']==a) if nxt else None))
    for scope,data in [('online',levels),('vs_parent',pairs)]:
        for s in [0,2026,2027,2028]:
            for g in ['all','D','E']:
                part=[v for v in data if (not s or s==v['seed']) and (g=='all' or g==v['group'])]
                for key in ['J','f','ic','bc']:
                    x,y=np.array([[v[key],v['l2']] for v in part]).T
                    out.append(dict(scope=scope,seed=s,group=g,metric=key,n=len(x),
                        pearson=pearsonr(x,y).statistic,spearman=spearmanr(x,y).statistic,
                        drops=int((x<0).sum()),wrong=int(((x<0)&(y>0)).sum())))
        table(dest/(scope+'.csv'),data)
    table(dest/'online_correlation.csv',out)
    table(dest/'positive_rejected.csv',reject)
    table(dest/'rollback.csv',roll)
    for g in 'DE':
        rb=[v for v in roll if v['group']==g]
        nr=[v for v in reject if v['group']==g and v['next_p'] is not None]
        print(prec,g,len(rb),[sum(r[k] for r in rb) for k in ('J_fail','ic_fail','bc_fail','other','lost_seconds')],
              'positive rejected with next',len(nr),sum(v['next_change']>0 for v in nr))
    for v in out:
        if v['seed']==0 and v['group']=='all' and v['metric']=='J':print(v)


if __name__=='__main__':
    for prec in ['float64','float32']:compute(prec)
