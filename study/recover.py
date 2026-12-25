"""只读 V1，每轮重算并核对两条候选的日志，补齐落选权重。"""
import copy,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import torch
from src.run import load,write
from src.engine import Trial,restore
from src.control import Bandit

ROOT=Path('runs/study')

def strip(r):
    if isinstance(r,dict):
        return {k:strip(v) for k,v in r.items() if k not in ('seconds','peak_MiB','train_s')}
    return r

class Recorder(Trial):
    def train(self,z,count):
        hist=super().train(z,count)
        self.candidates.append(copy.deepcopy(self.net.state_dict()))
        return hist

def recover(prec,s):
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    for g in 'DE':
        old=Path('runs')/('pilot-'+prec)/str(s)/g
        dest=ROOT/'restored'/prec/str(s)/g
        dest.mkdir(exist_ok=True,parents=True)
        c=SimpleNamespace(**json.loads((old/'config.json').read_text())['config'])
        job=Recorder(c,s,g,'cpu')
        for k in range(1,c.rounds+1):
            path=dest/f'{k:03}.pt'
            if path.exists():continue
            prev=load(old/f'{k-1:03}.pt')
            restore(job.net,job.opt,prev['snap'])
            job.cost=prev['row']['cost']
            job.policy=Bandit(c,prev['policy'])
            job.candidates=[]
            row=job.run_round(k)
            assert strip(row)==strip(load(old/path.name)['row'])
            torch.save(dict(row=row,U=job.candidates[0],A=job.candidates[1]),path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
            print(s,g,k,round(time.monotonic()-t,2),flush=True)
    print('OK',prec,s)

if __name__=='__main__':
    recover(sys.argv[1],int(sys.argv[2]))
