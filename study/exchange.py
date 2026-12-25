"""穷举结果在所有控制器之间复用。测试误差在动作训练和主实验结束后读取。"""
import numpy as np
import json
from src.run import load
from src.analyze import table
from src.control import Bandit
from .scores import choose,score
from .offline import Assessor,OUT,ROOT


def swap():
    ev=Assessor()
    c=ev.c
    gains=[]; actions=[]
    for s in c.seeds:
        for k in c.swap_rounds:
            d=ROOT/'formal'/str(s)/c.swap_parent
            parent=load(d/f'{k:03}.pt')
            parent_l2=ev.metric(parent['snap'][0])['l2']
            values=[]
            for i,alpha in enumerate([0.]+c.actions):
                result=load(ROOT/'swap'/str(s)/f'{k:03}-{i}.pt')
                r=result['row']
                assert r['alpha']==alpha and r['start_hash']==parent['row']['end_hash']
                assert r['steps']==c.steps
                l2=float(np.linalg.norm(ev.predict(result['weights'])-ev.u)/np.linalg.norm(ev.u))
                actions.append(dict(seed=s,k=k,alpha=alpha,l2=l2,parent_l2=parent_l2,J=r['val']['J'],
                                    parent_J=r['parent']['J'],steps=c.steps,seconds=r['seconds']+r['common_s'],
                                    train_s=r['train_s'],rss=r['rss']))
                values.append((r['val'],l2))
            P=r['parent']
            U,uniform=values[0]
            for g in 'DF':
                scores=[]; actual=[]
                for a,l in values[1:]:
                    win=choose(g,P,U,a,c)[0]
                    retained={'A':l,'U':uniform,'P':parent_l2}[win]
                    scores.append([np.log(P['J']/a['J']),np.log(score(g,P,c)/score(g,a,c)),
                             np.log(parent_l2/l),parent_l2-l,float(l<min(parent_l2,uniform)),
                             float(l==min(v for _,v in values[1:])),np.log(parent_l2/retained),
                             np.log(uniform/l)])
                for mode,source in [('same',s),('cross',s^1)]:
                    for v in c.versions:
                        memory=load(ROOT/'formal'/str(source)/g/f'{v:03}.pt')['policy']
                        prob=np.asarray(Bandit(c,memory).state()['prob'])
                        assert abs(prob.sum()-1)<1e-12
                        if v==0:assert np.allclose(prob,1/3)
                        expected=prob@np.array(scores)
                        keys='J_gain score_gain l2_gain absolute quality best retained_gain relative_uniform'.split()
                        gains.append(dict(group=g,mode=mode,seed=s,source=source,k=k,version=v,
                                     p0=prob[0],p1=prob[1],p2=prob[2],**dict(zip(keys,expected))))
    assert len(actions)==96 and sum(r['steps'] for r in actions)==24000
    table(OUT/'swap_actions.csv',actions)
    table(OUT/'swap_expectation.csv',gains)
    print('SWAP_EVAL_OK',len(gains),sum(r['seconds'] for r in actions),flush=True)


if __name__=='__main__':swap()
