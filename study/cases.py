"""列出所有 F/G 首次分叉，不只选取成功例；对 D/E 进行完全相同的检查。"""
import json
from .run import ROOT,config
from .stats import OUT,read
from src.analyze import table


def cases():
    c=config('formal')
    hist=read('trajectory')
    result=[]
    for pair in ['DE','FG']:
        for s in c.seeds:
            diffs=0
            for k in range(1,c.rounds+1):
                a,b=[json.loads((ROOT/'formal'/str(s)/g/f'{k:03}.json').read_text()) for g in pair]
                if a['end_hash']==b['end_hash']:continue
                diffs+=1
                if diffs!=1:continue
                assert a['start_hash']==b['start_hash'] and a['draw']==b['draw']
                for row in (a,b):
                    t=[v for v in hist if int(v['seed'])==s and v['group']==row['group']]
                    result.append(dict(pair=pair,seed=s,k=k,group=row['group'],draw=row['draw'],alpha=row['alpha'],
                        chosen=row['chosen'],prob=row['before']['prob'],reward=row['reward'],before=t[k-1]['l2'],
                        after=t[k]['l2'],final=t[-1]['l2'],parent=row['start_hash']))
            print(pair,s,'不同保留版本数',diffs)
    if result:table(OUT/'first_divergence.csv',result)


if __name__=='__main__':cases()
