"""只读已完成的整套实验。测试结果不能影响训练或控制器。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .physics import PINN, evaluate
from .sampling import points, rng
from .reference import grid
from .control import decision, Bandit
from .engine import fingerprint
from .run import load, write


def table(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(d, c, seed, g):
    rows = []
    for k in range(c.rounds+1):
        data = load(d/f'{k:03}.pt')
        row = json.loads((d/f'{k:03}.json').read_text())
        assert data['row'] == row and row['end_hash'] == fingerprint(data['snap'])
        assert (row['seed'],row['group'],row['k']) == (seed,g,k)
        assert row['cost'] == c.pretrain+2*k*c.steps
        if k:
            branches = row['branches']
            assert sum(v['steps'] for v in branches.values()) == 2*c.steps
            assert all(v['start_hash']==rows[-1]['end_hash'] for v in branches.values())
            if g in 'DE':
                b = Bandit(c,rows[-1]['after'] if k>1 and g=='D' else None)
                assert row['before']==b.state()
                assert np.searchsorted(np.cumsum(b.state()['prob']),row['draw'])==row['action']
                winner, ok, r, y = decision(row['parent'],branches['U']['val'],branches['A']['val'],c)
                assert (winner,ok,r,y)==(row['chosen'],row['valid'],row['reward'],row['scaled'])
                b.update(row['action'],y)
                assert row['after']==b.state()==data['policy']
                if winner=='P':
                    assert rows[-1]['end_hash']==row['end_hash']
        rows.append(row)
    return rows


def describe(x):
    return dict(mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)) if len(x)>1 else None)


def analyze(root):
    if not root.resolve().is_relative_to(Path('runs').resolve()):
        raise ValueError('仅分析 runs/ 下的项目实验')
    cfg = json.loads(next(root.glob('*/A/config.json')).read_text())['config']
    c = SimpleNamespace(**cfg)
    for s in c.seeds:
        for g in 'ABCDE':
            d = root/str(s)/g
            assert (d/f'{c.rounds:03}.pt').exists(), d
            assert json.loads((d/'config.json').read_text())['config']==cfg
    out = root/'metrics'
    out.mkdir(exist_ok=True)
    torch.set_default_dtype(torch.float64)
    X,T,ref,ref_diff = grid(c)
    z = torch.tensor(np.column_stack([X.ravel(),T.ravel()]))
    local = (abs(X)<=.1)&(T>=.4)
    net = PINN(c)
    # 固定独立审计点。所有方法与种子共享，不参与选模。
    audit_data = tuple(torch.tensor(a) for a in points(rng(9127,0,99), c.n_val, c))
    final, trajectory, traces, paired = [],[],[],[]
    for seed in c.seeds:
        start, pre = set(), set()
        results = {}
        for g in 'ABCDE':
            d = root/str(seed)/g
            rows = audit(d,c,seed,g)
            start.add(rows[0]['initial_hash'])
            pre.add(rows[0]['end_hash'])
            elapsed = 0.
            for k,row in enumerate(rows):
                net.load_state_dict(load(d/f'{k:03}.pt')['snap'][0])
                elapsed += row['seconds']
                with torch.no_grad():
                    pred = torch.cat([net(v) for v in z.split(c.chunk)]).numpy().reshape(ref.shape)
                err = pred-ref
                phys = evaluate(net,audit_data,c)
                values = dict(seed=seed,group=g,k=k,updates=row['cost'],seconds=elapsed,
                              l2=np.linalg.norm(err)/np.linalg.norm(ref), mse=np.mean(err**2),
                              max_abs=abs(err).max(), local_rmse=np.mean(err[local]**2)**.5,
                              pde=phys['f'], ic=phys['ic'], bc=phys['bc'],J=phys['J'],
                              peak_MiB=max(r['peak_MiB'] for r in rows[:k+1]))
                if k==0:
                    initial_l2=values['l2']
                values['log_gain_s']=np.log(initial_l2/values['l2'])/max(elapsed-rows[0]['seconds'],1e-12)
                trajectory.append(values)
                if k and g in 'DE':
                    before,after=row['before'],row['after']
                    u,a = (row['branches'][key]['val'] for key in ('U','A'))
                    traces.append(dict(seed=seed,group=g,k=k,draw=row['draw'],alpha=row['alpha'],
                                       P=row['parent']['J'],U=u['J'],A=a['J'],chosen=row['chosen'],
                                       reward=row['reward'],scaled=row['scaled'],prob=before['prob'],
                                       Q=before['Q'],next_prob=after['prob'],next_Q=after['Q']))
            results[g]=values['l2']
            final.append(values)
            np.savez_compressed(out/f'{seed}-{g}.npz',X=X,T=T,reference=ref,prediction=pred)
        assert len(start)==len(pre)==1
        paired.append(dict(seed=seed,**{a+'_'+b:np.log(results[a]/results[b])
                              for a,b in [('A','B'),('B','C'),('C','D'),('E','D')]}))
        print('audit OK',seed,' '.join(f'{k}={v:.7f}' for k,v in results.items()),flush=True)
    for name,records in [('final',final),('trajectory',trajectory),('controller',traces),('paired',paired)]:
        table(out/(name+'.csv'),records)
    stats = {g:{key:describe([r[key] for r in final if r['group']==g])
                for key in list(final[0])[4:]} for g in 'ABCDE'}
    write(out/'summary.json',dict(groups=stats,ref_max_diff=ref_diff,
          paired={k:describe([r[k] for r in paired]) for k in list(paired[0])[1:]}))
    for g in 'ABCDE':
        print(g,' '.join(f"{k}={stats[g][k]['mean']:.6g}" for k in ['l2','pde','seconds']))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    analyze(p.parse_args().root)
