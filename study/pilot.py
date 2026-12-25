"""V1 离线诊断。相关系数只作描述，不对重复观测做显著性检验。"""
from pathlib import Path
from types import SimpleNamespace
import json,csv,sys
import numpy as np
import torch
from scipy.stats import pearsonr,spearmanr
from src.physics import PINN
from src.analyze import table
from src.run import load,write
from .recover import ROOT


def read(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))


def inspect(prec):
    base=Path('runs')/('pilot-'+prec)
    dest=ROOT/('diagnosis-'+prec)
    dest.mkdir(exist_ok=True)
    rows=read(base/'metrics/trajectory.csv')
    vars_=['J','pde','ic','bc','l2']
    states={(int(x['seed']),x['group'],int(x['k'])):
            np.array([float(x[v]) for v in vars_]) for x in rows}
    corr=[]; branches=[]; profiles=[]; changes=[]; budget=[]
    def describe(scope,g,s,arr):
        mat=np.stack(arr)
        for name,x in zip(vars_[:-1],mat.T):
            y=mat[:,-1]
            ok=np.ptp(x)>0 and np.ptp(y)>0
            corr.append(dict(scope=scope,group=g,seed=s,metric=name,n=len(x),
                pearson=float(pearsonr(x,y).statistic) if ok else None,
                spearman=float(spearmanr(x,y).statistic) if ok else None,
                drops=int((x<0).sum()),contradictions=int(((x<0)&(y>0)).sum())))
    describe('levels','all',0,list(states.values()))
    paired=[]
    for s in (2026,2027,2028):
        desc=[v for (i,g,k),v in states.items() if i==s]
        describe('levels','all',s,desc)
        for g in 'ABCDE':
            d=base/str(s)/g
            c=SimpleNamespace(**json.loads((d/'config.json').read_text())['config'])
            net=PINN(c).double()
            data=np.load(base/'metrics'/f'{s}-{g}.npz')
            ref=data['reference']
            z=torch.tensor(np.column_stack([data['X'].ravel(),data['T'].ravel()]),dtype=torch.float64)
            def field(w):
                net.load_state_dict(w)
                with torch.no_grad():
                    return torch.cat([net(v) for v in z.split(2048)]).numpy().reshape(ref.shape)
            vs=[states[s,g,k] for k in range(11)]
            describe('levels',g,s,vs)
            delta=np.diff(vs,axis=0)
            describe('delta',g,s,delta)
            nback=0; seconds=0.; discarded=0.; train=0.
            for k in range(11):
                r=json.loads((d/f'{k:03}.json').read_text())
                seconds+=r['seconds']
                pred=field(load(d/f'{k:03}.pt')['snap'][0])
                local=(abs(data['X'])<=.1)&(data['T']>=.4)
                profiles.append(dict(seed=s,group=g,k=k,amp=np.linalg.norm(pred)/np.linalg.norm(ref),
                  projection=(pred*ref).sum()/(ref*ref).sum(),ic_rmse=np.mean((pred[0]-ref[0])**2)**.5,
                  ic_amp=np.linalg.norm(pred[0])/np.linalg.norm(ref[0]),peak=abs(pred).max(),
                  local=np.mean((pred[local]-ref[local])**2)**.5))
                if k==0:continue
                changes.append(dict(seed=s,group=g,k=k,**dict(zip(vars_,delta[k-1]))))
                train+=sum(v['train_s'] for v in r['branches'].values())
                if g not in 'DE':continue
                recovered=load(ROOT/'restored'/prec/str(s)/g/f'{k:03}.pt')
                parent=r['parent']; start=vs[k-1][-1]
                nback+=r['chosen']=='P'
                pair=[]
                for a,b in r['branches'].items():
                    if a!=r['chosen']:discarded+=b['train_s']
                    v=b['val']; i=r['action']
                    l2=np.linalg.norm(field(recovered[a])-ref)/np.linalg.norm(ref)
                    if r['chosen']==a:assert abs(l2-vs[k][-1])<1e-11
                    pair.append(np.array([v['J'],v['f'],v['ic'],v['bc'],l2]))
                    hit=[int(v[m]>parent[m]*(1+c.guard_rel)+c.guard_abs) for m in ('ic','bc')]
                    bad=int(v['J']>=parent['J'])
                    assert bool(bad or any(hit))!=r['valid'][a]
                    branches.append(dict(seed=s,group=g,k=k,branch=a,chosen=r['chosen'],alpha=b['alpha'],
                         reward=r['reward'],valid=r['valid'][a],J_fail=bad,ic_fail=hit[0],bc_fail=hit[1],
                         other=0,dp=r['after']['prob'][i]-r['before']['prob'][i],
                         next_dp=(r['after']['prob'][i]-r['before']['prob'][i]) if g=='D' and k<10 else 0.,
                         dJ=v['J']-parent['J'],dl2=l2-start,l2=l2,J=v['J']))
                paired.append((s,g,pair[1]-pair[0]))
            budget.append(dict(seed=s,group=g,steps=3000,retained=3000 if g in 'ABC' else 2000-100*nback,
                    full_rollback=200*nback,seconds=seconds,branch_train_s=train,discarded_s=discarded))
    for g in ['all',*'ABCDE']:
        part=[r for r in changes if g=='all' or r['group']==g]
        describe('delta',g,0,[[r[v] for v in vars_] for r in part])
    for g in ['all','D','E']:
        for seed in [0,2026,2027,2028]:
            describe('siblings',g,seed,[v for s,b,v in paired if (g=='all' or b==g) and (not seed or seed==s)])
    for name,items in [('correlation',corr),('field',profiles),('branches',branches),('delta',changes),('budget',budget)]:
        table(dest/(name+'.csv'),items)
    for r in corr:
        if r['seed']==0 and r['group']=='all':print(r)
    for g in 'DE':
        a=[r for r in branches if r['group']==g]
        rejected=[r for r in a if r['branch']=='A' and r['reward']>0 and r['chosen']!='A']
        print(g,'positive rejected, next p raised',len(rejected),sum(r['next_dp']>0 for r in rejected))
        rb=[r for r in a if r['chosen']=='P']
        print('rollback branches',len(rb),[sum(r[v] for r in rb) for v in ['J_fail','ic_fail','bc_fail']])
        print('accepted J drop but L2 up',sum(r['dl2']>0 for r in a if r['chosen']==r['branch']))
    for g in 'ABCDE':
        print(g,'amp/ic_amp/icrmse/local',np.mean([[r[v] for v in ('amp','ic_amp','ic_rmse','local')]
               for r in profiles if r['k']==10 and r['group']==g],axis=0))

if __name__=='__main__':
    inspect(sys.argv[1])
