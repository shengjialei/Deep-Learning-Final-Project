"""冻结训练以外的独立评测。所有模型使用完整时空网格，固定均匀审计点。"""
import json,sys,time,os
from pathlib import Path
import numpy as np
import torch
from src.physics import PINN,evaluate
from src.engine import fingerprint
from src.control import Bandit
from src.reference import grid
from src.run import load,write
from src.sampling import points,rng
from .scores import choose,score
from .run import ROOT,config

OUT=ROOT/'analysis'


class Assessor:
    def __init__(self):
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        self.c=c=config('formal')
        self.net=PINN(c)
        OUT.mkdir(exist_ok=True)
        f=OUT/'grid.npz'
        if not f.exists():
            x,t,u,diff=grid(c)
            tmp=f.with_name(f'{os.getpid()}.npz')
            np.savez(tmp,x=x,t=t,u=u,diff=diff)
            tmp.replace(f)
        with np.load(f) as v:
            x,t,self.u=v['x'],v['t'],v['u']
            assert v['diff']<1e-9 and self.u.shape==(c.nt,c.nx)
        self.local=(abs(x)<=.1)&(t>=.4)
        self.coords=torch.tensor(np.column_stack([x.ravel(),t.ravel()]))
        self.audit=tuple(torch.tensor(y) for y in points(rng(9127,0,99),c.n_val,c))

    @torch.no_grad()
    def predict(self,state):
        self.net.load_state_dict(state)
        return torch.cat([self.net(q) for q in self.coords.split(4096)]).numpy().reshape(self.u.shape)

    def metric(self,w):
        pred=self.predict(w)
        err=pred-self.u
        v=evaluate(self.net,self.audit,self.c)
        return dict(l2=float(np.linalg.norm(err)/np.linalg.norm(self.u)),mse=float(np.mean(err**2)),
          max_abs=float(abs(err).max()),local=float(np.mean(err[self.local]**2)**.5),pde=v['f'],
          ic=v['ic'],bc=v['bc'],J=v['J'],amp=float(np.linalg.norm(pred)/np.linalg.norm(self.u)))

    def one(self,s,g):
        c=self.c
        d=ROOT/'formal'/str(s)/g
        assert json.loads((d/'config.json').read_text())['config']==vars(c)
        dual=g in 'DEFG'
        hist=[]; comparisons=[]; policies=[]; model_cache={}
        sums=dict(seconds=0.,train_s=0.,sampling_s=0.,validation_s=0.,rss=0.,kept=0,discard_s=0.,
                  changed=0,rollback=0,adaptive=0,uniform=0,positive=0,conflict=0,relaxed=0)
        b=Bandit(c)
        for k in range(c.rounds+1):
            obj=load(d/f'{k:03}.pt')
            r=obj['row']
            assert r==json.loads((d/f'{k:03}.json').read_text())
            assert r['end_hash']==fingerprint(obj['snap'])
            if not k:
                initial=r['initial_hash']; pre=r['end_hash']
            assert r['cost']==c.pretrain+2*k*c.steps
            for key in ('seconds','train_s','sampling_s','validation_s','kept'):
                sums[key]+=r[key]
            sums['rss']=max(sums['rss'],r['rss'])
            h=r['end_hash']
            if h not in model_cache:model_cache[h]=self.metric(obj['snap'][0])
            m=model_cache[h]
            if k:
                assert r['start_hash']==prev_hash and r['streak_before']==streak
                assert all(x['start_hash']==prev_hash for x in r['branches'].values())
                assert sum(x['steps'] for x in r['branches'].values())==2*c.steps
                prev=hist[-1]
                tag=r['chosen']
                if dual:
                    if g in 'EG':b=Bandit(c)
                    assert b.state()==r['before']
                    a=r['action']
                    assert a==np.searchsorted(np.cumsum(b.state()['prob']),r['draw'])
                    assert r['alpha']==c.actions[a]
                    win,valid,raw,y=choose(g,r['parent'],r['branches']['U']['val'],r['branches']['A']['val'],c,streak)
                    assert (win,valid,raw,y)==(tag,r['valid'],r['reward'],r['scaled'])
                    b.update(a,y)
                    assert b.state()==obj['policy']==r['after']
                    if g in 'FG':assert raw<=0 or win=='A'
                    changed=int(int(r['draw']*3)!=a)
                    sums['changed']+=changed
                    sums['rollback']+=int(win=='P')
                    sums['adaptive']+=int(win=='A')
                    sums['uniform']+=int(win=='U')
                    sums['positive']+=int(raw>0)
                    sums['conflict']+=int(raw>0 and win!='A')
                    sums['relaxed']+=int(g in 'FG' and tag!='P' and
                        score(g,r['branches'][tag]['val'],c)>=score(g,r['parent'],c))
                    policies.append(dict(seed=s,group=g,k=k,alpha=r['alpha'],reward=raw,scaled=y,
                        chosen=tag,changed=changed,draw=r['draw'],**{'p'+str(j):v for j,v in enumerate(r['before']['prob'])},
                        **{'Q'+str(j):v for j,v in enumerate(r['after']['Q'])}))
                for name,v in r['branches'].items():
                    if name!=tag:sums['discard_s']+=v['train_s']
                    if tag==name:
                        if dual:assert fingerprint(obj['candidates'][name])==fingerprint(obj['snap'][0])
                        l=m['l2']
                    else:
                        pred=self.predict(obj['candidates'][name])
                        l=float(np.linalg.norm(pred-self.u)/np.linalg.norm(self.u))
                    p,vv=r['parent'],v['val']
                    comparisons.append(dict(seed=s,group=g,k=k,branch=name,chosen=tag,alpha=v['alpha'],
                         parent_l2=prev['l2'],l2=l,parent_J=p['J'],J=vv['J'],pde=vv['f'],ic=vv['ic'],bc=vv['bc'],
                         gain_J=float(np.log(p['J']/vv['J'])),gain_l2=float(np.log(prev['l2']/l)),
                         gain=float(np.log(score(g,p,c)/score(g,vv,c))),train_s=v['train_s']))
                if tag=='P':assert h==prev_hash
            hist.append(dict(seed=s,group=g,k=k,updates=r['cost'],path=sums['kept'],seconds=sums['seconds'],**m))
            prev_hash=h; streak=r['streak']
        kept=[r for r in comparisons if r['chosen']==r['branch']]
        assert sums['kept']==c.pretrain+sum(c.steps if dual else 2*c.steps for r in kept)
        assert int(next(iter(obj['snap'][1]['state'].values()))['step'])==sums['kept']
        def agreement(records,key):
            return float(np.mean([(r[key]>0)==(r['gain_l2']>0) for r in records])) if records else None
        final=dict(seed=s,group=g,**m,**sums,steps=hist[-1]['updates'],lost=hist[-1]['updates']-sums['kept'],
          accept=len(kept)/c.rounds,rollback_rate=sums['rollback']/c.rounds,
          adaptive_rate=sums['adaptive']/c.rounds if dual else None,
          positive_rate=sums['positive']/c.rounds if dual else None,
          agree=agreement(comparisons,'gain'),common_agree=agreement(comparisons,'gain_J'),
          kept_agree=agreement(kept,'gain'),eff=float(np.log(hist[0]['l2']/m['l2'])/(sums['seconds']-hist[0]['seconds'])))
        write(OUT/f'{s}-{g}.json',dict(final=final,trajectory=hist,branches=comparisons,policy=policies,
               initial=initial,pre=pre))
        print('audit OK',s,g,flush=True)


if __name__=='__main__':
    evaluator=Assessor()
    if len(sys.argv)>1:
        evaluator.one(int(sys.argv[1]),sys.argv[2])
    else:
        for s in evaluator.c.seeds:
            for g in evaluator.c.groups:evaluator.one(s,g)
