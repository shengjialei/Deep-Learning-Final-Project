"""定位回退原因，核验相同随机分位数下记忆对动作的影响。"""
import argparse
import json
from pathlib import Path
import numpy as np
from .analyze import table
from .run import write


def diagnose(root):
    if not root.resolve().is_relative_to(Path('runs').resolve()):
        raise ValueError('仅支持 runs/ 路径')
    cfg = json.loads(next(root.glob('*/A/config.json')).read_text())['config']
    details,totals=[],{}
    for g in 'DE':
        records=[]
        for s in cfg['seeds']:
            d=root/str(s)/g
            for k in range(1,cfg['rounds']+1):
                r=json.loads((d/f'{k:03}.json').read_text())
                a0=cfg['actions'][min(int(r['draw']*len(cfg['actions'])),len(cfg['actions'])-1)]
                guards=[]
                for key in ('U','A'):
                    v=r['branches'][key]['val']
                    p=r['parent']
                    if v['J'] < (1-cfg['min_gain'])*p['J']:
                        guards.extend([key+'_'+m for m in ('ic','bc')
                                 if v[m]>(1+cfg['guard_rel'])*p[m]+cfg['guard_abs']])
                rec=dict(group=g,seed=s,k=k,chosen=r['chosen'],alpha=r['alpha'],no_memory=a0,
                         changed=int(r['alpha']!=a0),reward=r['reward'],guard_hits=' '.join(guards),
                         guard_rollback=int(r['chosen']=='P' and bool(guards)))
                details.append(rec)
                records.append(rec)
        chosen=[r['chosen'] for r in records]
        rewards=np.array([r['reward'] for r in records])
        totals[g]=dict(U=chosen.count('U'),A=chosen.count('A'),P=chosen.count('P'),
                       changed=sum(r['changed'] for r in records),
                       guard_rollback=sum(r['guard_rollback'] for r in records),
                       unused_steps=(len(records)+chosen.count('P'))*cfg['steps'],
                       positive=int((rewards>0).sum()),mean_advantage=float(rewards.mean()))
        print(g,totals[g])
    table(root/'metrics'/'decisions.csv',details)
    write(root/'metrics'/'decisions.json',totals)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    diagnose(p.parse_args().root)
