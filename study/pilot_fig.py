from .render import panels,save,COL,LS,MK,plt,np,line
from .pilot import read
from .run import ROOT

def make():
    folder=ROOT/'diagnosis-float64'
    changes=read(folder/'delta.csv')
    pairs=read(folder/'branches.csv')
    profiles=read(folder/'field.csv')
    corr=read(folder/'correlation.csv')
    for scope in ['delta','siblings']:
        fig,axes=panels(2,2,(9.5,7))
        for ax,metric,name in zip(axes.flat,['J','pde','ic','bc'],['综合验证损失','方程残差均方','初值均方误差','边界均方误差']):
            if scope=='delta':
                x=[float(r[metric]) for r in changes]
                y=[float(r['l2']) for r in changes]
                label='相邻轮差值'
            else:
                # 旧版落选分支没有逐项导出，直接从原记录取同一轮候选差
                import json
                x=[]; y=[]
                for u,a in zip(pairs[::2],pairs[1::2]):
                    ss=u['seed']; gg=u['group']; k=int(u['k'])
                    rec=json.loads((ROOT.parent/'pilot-float64'/ss/gg/f'{k:03}.json').read_text())
                    key='f' if metric=='pde' else metric
                    x.append(rec['branches']['A']['val'][key]-rec['branches']['U']['val'][key])
                    y.append(float(a['l2'])-float(u['l2']))
                label='自适应减均匀'
            r=next(v for v in corr if v['scope']==scope and v['group']=='all' and v['seed']=='0' and v['metric']==metric)
            ax.scatter(x,y,s=15,color=COL[3],alpha=.64,lw=.4,edgecolor='k')
            ax.axhline(0,c='k',lw=.6);ax.axvline(0,c='k',lw=.6)
            ax.set(xlabel=f'{name}（{label}）',ylabel='相对 L2 误差变化',
                   title="Pearson %.2f    Spearman %.2f"%(float(r['pearson']),float(r['spearman'])))
            ax.locator_params(axis='x',nbins=5)
        save(fig,'pilot_'+scope)
    fig,axes=panels(1,2,(10,4))
    for ax,key,title in zip(axes,['amp','ic_amp'],['全场幅值比','初值幅值比']):
        for i,g in enumerate('ABCDE'):
            y=np.array([float(r[key]) for r in profiles if r['group']==g]).reshape(3,11)
            line(ax,np.arange(11),y.mean(0),i,g)
        ax.axhline(1,color='k',ls=':',lw=.7)
        ax.set(xlabel='外层轮次',ylabel='预测与参考的 L2 范数之比',title=title)
        ax.legend(ncols=5,loc='upper center',bbox_to_anchor=(.5,-.20),columnspacing=1)
    save(fig,'pilot_amplitude')


if __name__=='__main__':make()
