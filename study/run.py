import argparse, json,os,sys,time,fcntl
from pathlib import Path
from types import SimpleNamespace
import torch
from src.engine import Trial,restore,snapshot,fingerprint
from src.control import Bandit
from src.run import write,load
from .protocol import advance
from .recover import ROOT


def clean(r):
    if isinstance(r,dict):
        return {k:clean(v) for k,v in r.items() if k not in
                ('seconds','rss','train_s','sampling_s','validation_s')}
    return r


def config(name):
    return SimpleNamespace(**json.loads(Path('configs',name+'.json').read_text()))


def execute(name,seed,g,out,resume=False,replay=None,stop=None):
    c=config(name)
    assert g in c.groups and seed in c.seeds and Path(out).name==out and out not in ('','..','.')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    d=ROOT/out/str(seed)/g
    d.mkdir(exist_ok=resume or replay is not None,parents=True)
    lock=(d/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta=dict(config=vars(c),seed=seed,group=g,torch=str(torch.__version__),threads=1,device='cpu')
    if (d/'config.json').exists():assert json.loads((d/'config.json').read_text())==meta
    else:write(d/'config.json',meta)
    last=c.rounds if stop is None else stop
    first=0
    while first<=last and (d/f'{first:03}.pt').exists():first+=1
    if replay is not None:first=last=replay
    if first>last:return
    assert 0<=first<=last<=c.rounds
    job=Trial(c,seed,g,'cpu')
    streak=0
    if first:
        prev=load(d/f'{first-1:03}.pt')
        restore(job.net,job.opt,prev['snap'])
        job.policy=Bandit(c,prev['policy'])
        job.cost=prev['row']['cost']
        streak=prev['row']['streak']
        assert fingerprint(snapshot(job.net,job.opt))==prev['row']['end_hash']
    for k in range(first,last+1):
        row,candidates=advance(job,k,streak)
        streak=row['streak']
        file=d/f'{k:03}.pt'
        if replay is not None:
            old=load(file)
            assert clean(row)==clean(old['row'])
            assert fingerprint(candidates)==fingerprint(old['candidates'])
            print('REPLAY_OK',file,flush=True)
            return
        assert not file.exists()
        record=dict(row=row,snap=snapshot(job.net,job.opt),policy=job.policy.state(),candidates=candidates)
        torch.save(record,file.with_suffix('.part'))
        write(file.with_suffix('.json'),row)
        file.with_suffix('.part').replace(file)
        print(time.strftime('%F %T'),d,k,row['chosen'],job.cost,round(row['seconds'],2),flush=True)
    print('OK',d,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['develop','formal','smoke'])
    p.add_argument('seed',type=int)
    p.add_argument('group',choices=list('ABCDEFG'))
    p.add_argument('--out')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--replay',type=int)
    p.add_argument('--stop',type=int)
    a=p.parse_args()
    execute(a.name,a.seed,a.group,a.out or a.name,a.resume,a.replay,a.stop)
