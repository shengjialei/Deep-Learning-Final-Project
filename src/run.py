"""统一训练入口；第 0 轮为预训练。检查点是每轮的提交记录。"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import torch
from .engine import Trial, restore, snapshot, fingerprint
from .control import Bandit


def write(path, value):
    temp = path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def load(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)


def execute(c, seed, group, folder, device, resume=False, stop=None, replay=None):
    d = Path(folder)/str(seed)/group
    meta = dict(config=vars(c), seed=seed, group=group, device=device,
                torch=str(torch.__version__), gpu=os.getenv('CUDA_VISIBLE_DEVICES',''))
    if not resume and replay is None:
        d.mkdir(parents=True, exist_ok=False)
        write(d/'config.json', meta)
    elif json.loads((d/'config.json').read_text()) != meta:
        raise ValueError('配置、设备或版本不匹配，拒绝混合结果')
    job = Trial(c,seed,group,device)
    last = replay if replay is not None else (c.rounds if stop is None else stop)
    if not 0 <= last <= c.rounds:
        raise ValueError('轮次超出范围')
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    first = 0
    while first <= last and (d/f'{first:03}.pt').exists():
        first += 1
    if replay is not None:
        first = replay
    if first:
        prev = load(d/f'{first-1:03}.pt', device)
        restore(job.net, job.opt, prev['snap'])
        job.cost = prev['row']['cost']
        job.policy = Bandit(c, prev['policy'])
        assert fingerprint(snapshot(job.net,job.opt)) == prev['row']['end_hash']
    for k in range(first,last+1):
        t = time.perf_counter()
        row = job.run_round(k)
        row['peak_MiB'] = torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.
        file = d/f'{k:03}.pt'
        if replay is not None:
            expected = load(file)['row']
            def strip(x):
                if isinstance(x,dict):
                    return {k:strip(v) for k,v in x.items() if k not in ('seconds','train_s','peak_MiB')}
                return x
            assert strip(expected) == strip(row)
            print('replay OK',d,k)
            return
        record = dict(snap=snapshot(job.net,job.opt), row=row, policy=job.policy.state())
        temp = file.with_suffix('.part')
        torch.save(record, temp)
        write(d/f'{k:03}.json',row)
        temp.replace(file)
        print(d, k, row['chosen'], row['cost'], round(time.perf_counter()-t,3), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config', type=Path)
    p.add_argument('--out',required=True)
    p.add_argument('--groups',default='ABCDE')
    p.add_argument('--seed',type=int)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--replay',type=int)
    p.add_argument('--stop',type=int)
    p.add_argument('--precision',choices=['float32','float64'])
    a = p.parse_args()
    c = SimpleNamespace(**json.loads(a.config.read_text()))
    if a.precision:
        c.precision = a.precision
    if not Path(a.out).resolve().is_relative_to(Path('runs').resolve()):
        p.error('输出必须位于 runs/ 下')
    if a.device == 'cuda' and torch.cuda.device_count()!=1:
        p.error('需设置 CUDA_VISIBLE_DEVICES 为单卡')
    torch.use_deterministic_algorithms(True)
    for seed in ([a.seed] if a.seed is not None else c.seeds):
        for g in a.groups:
            if g not in 'ABCDE':
                p.error('错误的组别')
            execute(c, seed, g, a.out, a.device, a.resume, a.stop, a.replay)


if __name__ == '__main__':
    main()
