"""正式实验图。全部使用预先指定的代表种子和固定终点。"""
import json
import torch
from src.run import load
from src.sampling import rng,uniform,sample
from src.physics import errors
from .render import panels,save,line,np,COL,LS,MK,LABEL,plt
from .offline import Assessor,ROOT
from .stats import read


def legend(ax,n=4):
    ax.legend(ncol=n,loc='upper center',bbox_to_anchor=(.5,-.22),columnspacing=1.1,
              handlelength=2.4,handletextpad=.4)


def run(curves_only=False):
    ev=Assessor()
    c=ev.c
    final=read('final')
    tr=read('trajectory')
    policy=read('policy')
    rep=c.representative
    x=np.arange(25)
    cost=3+.5*x
    def arr(rows,key,g):
        return np.array([float(r[key]) for r in rows if r['group']==g])
    for metric,title,filename in [('l2','相对 L2 误差','01_l2'),('pde','独立审计点的方程残差均方','02_pde')]:
        fig,a=panels(size=(8.2,5.3))
        for i,g in enumerate(c.groups):
            vals=arr(tr,metric,g).reshape(8,25)
            if g=='E' and np.array_equal(vals,arr(tr,metric,'D').reshape(8,25)):
                continue
            same=g=='D' and np.array_equal(vals,arr(tr,metric,'E').reshape(8,25))
            line(a,cost,vals.mean(0),i,'D 与 E 重合' if same else LABEL[i],3)
        a.set(xlabel='累计梯度更新（千步，含淘汰分支）',ylabel=title,yscale='log',xticks=np.arange(3,16,2))
        legend(a,3)
        save(fig,filename)
    if curves_only:return
    fig,a=panels(size=(8.5,4.5))
    vals=np.stack([arr(final,'l2',g) for g in c.groups])
    a.boxplot(vals.T,showfliers=False,widths=.5,medianprops=dict(color='k',linewidth=2))
    for j in range(8):
        a.scatter(np.arange(1,8)+(j-3.5)*.041,vals[:,j],s=22,c=COL[j%7],marker=MK[j%7],
                  edgecolors='k',linewidths=.4,zorder=4)
    a.set(xlabel='实验组（每组 8 个独立种子）',ylabel='终点相对 L2 误差',
          xticks=np.arange(1,8),xticklabels=list(c.groups))
    save(fig,'03_distribution')

    # 以矢量等值填色图表示原始时空网格，不把坐标或图例栅格化。
    root=ROOT/'formal'/str(rep)
    xx=np.linspace(-1,1,c.nx); tt=np.linspace(0,1,c.nt)
    fields={g:ev.predict(load(root/g/'024.pt')['snap'][0]) for g in c.groups}
    vmax=max(1,max(abs(p).max() for p in fields.values()))
    emax=max(abs(p-ev.u).max() for p in fields.values())
    for idx,groups in enumerate(['ABCE','DFG']):
        fig,axes=panels(len(groups),3,(11.5,len(groups)*2.45))
        for row,g in enumerate(groups):
            p=fields[g]
            for ax,v,heading,limit,cm in zip(axes[row],[ev.u,p,abs(p-ev.u)],
                     ['参考解',g+' 组预测','绝对误差'],[vmax,vmax,emax],['RdBu_r','RdBu_r','magma']):
                ax.grid(False)
                lo=0 if cm=='magma' else -limit
                im=ax.contourf(tt,xx,v.T,levels=np.linspace(lo,limit,61),cmap=cm)
                ax.set(xlabel='时间 t',ylabel='空间 x',title=heading,xticks=[0,.5,1])
                bar=fig.colorbar(im,ax=ax,ticks=np.linspace(lo,limit,5),format='%.2f')
                bar.ax.tick_params(labelsize=8)
        save(fig,'04_fields_'+str(idx+1))
    fig,axes=panels(2,3,(11.5,5.9))
    for row,g in enumerate('DF'):
        for a,k in zip(axes[row],[1,12,24]):
            ev.net.load_state_dict(load(root/g/f'{k-1:03}.pt')['snap'][0])
            pool=uniform(rng(rep,k,3),c.pool)
            e=errors(ev.net,torch.tensor(pool),c).numpy()
            alpha=json.loads((root/g/f'{k:03}.json').read_text())['alpha']
            z,_=sample(pool,e,alpha,rng(rep,k,4).random(c.n_f),c)
            a.scatter(z[:,1],z[:,0],s=1.5,color='#233C50',lw=0,alpha=.58)
            a.set(xlim=(0,1),ylim=(-1,1),title=f'{g} 组第 {k} 轮，α = {alpha}',xlabel='时间 t',ylabel='空间 x')
    save(fig,'05_sampling')

    for name,metric,title in [('06_policy','p','选择前动作概率'),('07_value','Q','反馈后历史价值 Q')]:
        fig,axes=panels(1,2,(10.5,4.2))
        for a,g in zip(axes,'DF'):
            for i,v in enumerate(c.actions):
                y=arr(policy,metric+str(i),g).reshape(8,24)
                line(a,x[1:],y.mean(0),i,f'α = {v}',3)
            a.set(xlabel='轮次',ylabel=title,title=LABEL[c.groups.index(g)],xticks=[1,4,8,12,16,20,24])
            a.set_ylim((0,1) if metric=='p' else (-1,1))
            legend(a,3)
        save(fig,name)
    fig,axes=panels(2,1,(9,6.6))
    for a,g in zip(axes,'DF'):
        rr=[r for r in policy if r['group']==g and int(r['seed'])==rep]
        a.axhline(0,color='k',lw=.7)
        a.plot(x[1:],[float(r['reward']) for r in rr],color='.6',lw=.9)
        for act,label,col,marker in zip('UAP',['接受均匀','接受自适应','回退'],[COL[1],COL[3],COL[5]],['s','^','X']):
            a.scatter(*[[float(r[key]) for r in rr if r['chosen']==act] for key in ['k','reward']],
                      marker=marker,label=label,s=40,color=col,zorder=3)
        a.set(xlabel='轮次',ylabel='原始奖励',title=LABEL[c.groups.index(g)],xticks=[1,4,8,12,16,20,24])
        legend(a,3)
    save(fig,'08_rewards')
    fig,axes=panels(1,2,(10,4.4))
    branches=read('branches')
    for a,g in zip(axes,'DF'):
        sub=[r for r in branches if r['group']==g]
        for tag,label,col,m in [(True,'保留',COL[3],'o'),(False,'落选',COL[5],'^')]:
            selected=[r for r in sub if (r['chosen']==r['branch'])==tag]
            a.scatter(*[[float(r[k]) for r in selected] for k in ['gain','gain_l2']],s=14,marker=m,
                      facecolor='none',edgecolor=col,lw=.65,label=label)
        a.axhline(0,c='k',lw=.7);a.axvline(0,c='k',lw=.7)
        a.set(title=LABEL[c.groups.index(g)],xlabel='相对父模型的物理对数改善',ylabel='相对 L2 对数改善')
        legend(a,2)
    save(fig,'09_alignment')

    for key,pairs in [('10_versions',['DF','EG']),('11_memory',['DE','FG'])]:
        fig,axes=panels(1,2,(10,4.5))
        for a,pair in zip(axes,pairs):
            for j in range(8):
                a.plot([0,1],[arr(final,'l2',g)[j] for g in pair],ls=LS[j%7],marker=MK[j%7],
                       c=COL[j%7],lw=1.35,label=str(c.seeds[j]),ms=5)
            a.set(xlim=(-.25,1.25),xticks=[0,1],xticklabels=[LABEL[c.groups.index(g)] for g in pair],
                  ylabel='终点相对 L2 误差')
            legend(a,4)
        save(fig,key)

    data=read('swap_seed')
    for no,mode,title in [('a','same','同种子独立轨迹'),('b','cross','交叉种子')]:
        fig,axes=panels(2,2,(10,7.2))
        for a,metric,ylab in zip(axes.flat,['J_gain','l2_gain','quality','retained_gain'],
                ['综合损失 J 对数改善','真实误差对数改善','优质动作概率','接受后真实误差对数改善']):
            for g,i in [('D',3),('F',5)]:
                xx2=np.arange(3)+(.035 if g=='F' else -.035)
                y=np.array([[float(r['value']) for r in data if r['mode']==mode and r['metric']==metric and
                      r['group']==g and int(r['version'])==m] for m in c.versions])
                a.errorbar(xx2,y.mean(1),yerr=y.std(1,ddof=1),marker=MK[i],ls=LS[i],capsize=4,color=COL[i],
                           label=LABEL[i])
            a.axhline(0,c='k',lw=.65)
            a.set(xticks=range(3),xticklabels=['初始','中期','最终'],ylabel=ylab,xlim=(-.35,2.35))
        fig.suptitle('控制器交换实验 · '+title+'（均值与种子间标准差）')
        axes[0,0].legend(loc='lower center',bbox_to_anchor=(.5,1.),ncol=2)
        save(fig,'12_exchange_'+no)


if __name__=='__main__':run()
