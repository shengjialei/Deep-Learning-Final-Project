"""正式实验统一双分支执行。重用 V1 的内层训练、采样、模型和状态恢复。"""
import time,resource
import numpy as np
from src.engine import Trial,snapshot,restore,fingerprint
from src.physics import evaluate,errors
from src.control import Bandit
from src.sampling import rng,points,uniform,sample
from .scores import choose


def advance(job,k,streak):
    c,s,g=job.c,job.seed,job.group
    start=time.monotonic()
    if not k:
        row=job.run_round(0)
        row.update(kept=c.pretrain,sampling_s=0.,validation_s=0.,train_s=row['seconds'],
                   streak=0,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        return row,{}
    dual=g in 'DEFG'
    row=dict(seed=s,group=g,k=k,branches={},streak_before=streak)
    parent=snapshot(job.net,job.opt)
    row['start_hash']=fingerprint(parent)
    val=job.tensors(points(rng(s,k,2),c.n_val,c))
    tick=time.monotonic()
    row['parent']=evaluate(job.net,val,c)
    valid_time=time.monotonic()-tick
    tick=time.monotonic()
    pool=uniform(rng(s,k,3),c.pool)
    draws=rng(s,k,4).random(c.n_f)
    err=errors(job.net,job.tensor(pool),c).numpy() if g in 'CDEFG' else np.zeros(c.pool)
    sampling_time=time.monotonic()-tick
    if dual:
        if g in 'EG':
            job.policy=Bandit(c)
        state=job.policy.state()
        u=float(rng(s,k,5).random())
        a=int(np.searchsorted(np.cumsum(state['prob']),u))
        row.update(before=state,draw=u,action=a,alpha=c.actions[a])
        choices=[('U',0.),('A',c.actions[a])]
    else:
        choices=[(g,c.rad if g=='C' else 0.)]
    versions={'P':parent}
    for name,alpha in choices:
        if dual:restore(job.net,job.opt,parent)
        rec=dict(alpha=alpha,start_hash=fingerprint(snapshot(job.net,job.opt)))
        assert rec['start_hash']==row['start_hash']
        tick=time.monotonic()
        if g=='A':z=job.z0
        else:
            z,rec['sampling']=sample(pool,err,alpha,draws,c)
            z=job.tensor(z)
        sampling_time+=time.monotonic()-tick
        tick=time.monotonic()
        rec['steps']=c.steps if dual else 2*c.steps
        rec['loss']=job.train(z,rec['steps'])
        rec['train_s']=time.monotonic()-tick
        tick=time.monotonic()
        rec['val']=evaluate(job.net,val,c)
        assert np.isfinite(list(rec['val'].values())).all()
        valid_time+=time.monotonic()-tick
        row['branches'][name]=rec
        versions[name]=snapshot(job.net,job.opt)
    if dual:
        U,A=row['branches'].values()
        choice,valid,raw,gain=choose(g,row['parent'],U['val'],A['val'],c,streak)
        restore(job.net,job.opt,versions[choice])
        job.policy.update(a,gain)
        row.update(chosen=choice,valid=valid,reward=raw,scaled=gain,after=job.policy.state())
    else:
        choice=g
        row['chosen']=g
    kept=0 if choice=='P' else row['branches'][choice]['steps']
    row.update(kept=kept,streak=streak+1 if choice=='P' else 0,cost=job.cost,
               end_hash=fingerprint(snapshot(job.net,job.opt)),sampling_s=sampling_time,
               validation_s=valid_time,train_s=sum(v['train_s'] for v in row['branches'].values()),
               seconds=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    assert job.cost==c.pretrain+2*k*c.steps
    if choice=='P':assert row['end_hash']==row['start_hash']
    return row,{key:versions[key][0] for key in ('U','A')} if dual else {}
