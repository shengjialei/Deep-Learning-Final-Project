"""直接呈现配对差与区间，说明端点和提案是两个不同问题。"""
from .render import panels,save,np,COL,MK
from .stats import read,OUT
from .tables import emit


def main():
    rows=read('paired')
    groups=[v for v in rows if v['metric']=='l2']
    diff=read('swap_differences')
    quality=[v for v in diff if v['metric']=='l2_gain' and v['contrast']=='24-0']
    fig,axs=panels(1,2,(11.5,4.4))
    for a,part,title,note in zip(axs,[groups,quality],
        ['终点相对 L2 配对差','交换实验：最终减初始'],
        ['误差差值（负值有利于前者）','真实对数改善量之差（正值有利于最终版本）']):
        labels=[]
        for i,r in enumerate(part):
            x,lo,hi=[float(r[k]) for k in ('mean','low','high')]
            col=COL[5 if (r.get('pair','').startswith('F') or r.get('group')=='F') else 3]
            a.errorbar(x,-i,xerr=[[max(0,x-lo)],[max(0,hi-x)]],marker=MK[i],capsize=4,color=col,lw=1.5)
            if 'pair' in r:labels.append(r['pair'].replace('-',' − '))
            else:labels.append(r['group']+(' 同种子' if r['mode']=='same' else ' 交叉'))
        a.axvline(0,c='k',ls='--',lw=.8)
        a.set(title=title,yticks=-np.arange(len(part)),yticklabels=labels,xlabel=note,ylim=(-len(part)+.4,.6))
        a.locator_params(axis='x',nbins=5)
    fig.suptitle('配对均值与 95% 重采样区间')
    save(fig,'13_contrasts')
    labels=list('ABCDEFG')
    raw=read('final')
    emit('matrix','终点相对 L2 误差',['种子']+labels,
        [[s]+[next(v['l2'] for v in raw if int(v['seed'])==s and v['group']==g) for g in labels]
            for s in range(2030,2038)])
    emit('examples','所有首次分叉轮次（F 与 G）',['种子','组','轮次','比例','决策','奖励','轮前误差','轮后误差'],
       [[v[k] for k in ['seed','group','k','alpha','chosen','reward','before','after']]
         for v in read('first_divergence')])
    emit('swap_raw','逐种子控制器交换，真实对数改善',['组','来源','种子','初始','中期','最终'],
         [[g,'同种子' if m=='same' else '交叉',s]+[r['value'] for r in read('swap_seed')
              if r['metric']=='l2_gain' and r['group']==g and r['mode']==m and int(r['seed'])==s]
               for g in 'DF' for m in ['same','cross'] for s in range(2030,2038)],16)


if __name__=='__main__':main()
