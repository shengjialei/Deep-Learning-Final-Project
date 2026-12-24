"""离线可视化。读已保存的配点随机流和父模型，重建候选采样。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import torch
from .run import load
from .physics import PINN, errors
from .sampling import uniform, rng, sample

COLORS=['#54667a','#ab6d03','#1b796d','#b63143','#6c54a6']


def save(fig, name):
    fig.savefig(name,dpi=160,bbox_inches='tight')
    plt.close(fig)


def plot(root):
    if not root.resolve().is_relative_to(Path('runs').resolve()):
        raise ValueError('仅在 runs/ 内作图')
    out = root/'figures'
    out.mkdir(exist_ok=True)
    metrics = root/'metrics'
    cfg = json.loads(next(root.glob('*/A/config.json')).read_text())['config']
    c = SimpleNamespace(**cfg)
    with (metrics/'trajectory.csv').open() as f:
        data = list(csv.DictReader(f))
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'font.size':10,'axes.titleweight':'bold'})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,key,title in zip(axes,['l2','pde'],['Relative L2 error','Independent residual MSE']):
        for g,col in zip('ABCDE',COLORS):
            vals = np.array([float(r[key]) for r in data if r['group']==g]).reshape(len(c.seeds),-1)
            x = c.pretrain + 2*c.steps*np.arange(c.rounds+1)
            ax.plot(x,vals.T,c=col,lw=.65,alpha=.26)
            ax.plot(x,vals.mean(0),'-o',ms=3,lw=2,c=col,label=g)
        ax.set(title=title,xlabel='Total updates (including rejected branches)',yscale='log')
        ax.grid(alpha=.18)
    axes[0].legend(ncol=5,fontsize=9)
    save(fig,out/'comparison.png')

    for s in c.seeds:
        d = root/str(s)/'D'
        rows=[json.loads((d/f'{k:03}.json').read_text()) for k in range(c.rounds+1)]
        it=np.arange(1,c.rounds+1)
        fig,axs=plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
        p=np.array([r['before']['prob'] for r in rows[1:]])
        for i,a in enumerate(c.actions):
            axs[0,0].plot(it,p[:,i],'-o',ms=4,color=COLORS[i+1],label=f'alpha {a}')
            q=[r['after']['Q'][i] for r in rows[1:]]
            axs[0,1].plot(it,q,'-o',ms=4,color=COLORS[i+1])
        axs[0,0].set(title='Action probabilities before training',ylim=(0,1))
        axs[0,0].legend(ncol=3,fontsize=8)
        axs[0,1].set(title='Discounted values after feedback')
        for k,r in enumerate(rows[1:],1):
            color={'A':COLORS[2],'U':COLORS[0],'P':COLORS[3]}[r['chosen']]
            axs[1,0].bar(k,r['reward'],color=color)
            axs[1,1].scatter(k,r['alpha'],color=color)
            axs[1,1].annotate(r['chosen'],(k,r['alpha']),xytext=(0,7),
                              textcoords='offset points',ha='center',color=color)
        axs[1,0].set(title='Log advantage over uniform')
        axs[1,0].axhline(0,lw=.8,color='k')
        axs[1,1].set(title='Proposed alpha and accepted branch',ylim=(0,1),yticks=c.actions)
        for ax in axs.flat:
            ax.set(xticks=it,xlabel='Round')
            ax.grid(alpha=.15)
        fig.suptitle(f'D / seed {s}     A = adaptive     U = uniform     P = rollback')
        save(fig,out/f'{s}-policy.png')

        fields=np.load(metrics/f'{s}-D.npz')
        X,T=fields['X'],fields['T']
        torch.set_default_dtype(getattr(torch,c.precision))
        net=PINN(c)
        net.load_state_dict(load(d/f'{c.rounds:03}.pt')['snap'][0])
        z=torch.as_tensor(np.column_stack([X.ravel(),T.ravel()]),dtype=getattr(torch,c.precision))
        residual=errors(net,z,c).abs().numpy().reshape(T.shape)
        ref,pred=fields['reference'],fields['prediction']
        fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
        for ax,F,title in zip(axs.flat,[ref,pred,abs(pred-ref),residual],
                               ['Cole-Hopf','D prediction','Absolute error','Absolute residual']):
            kw=dict(cmap='RdBu_r',vmin=-1,vmax=1) if F is ref or F is pred else dict(cmap='magma')
            im=ax.pcolormesh(T,X,F,shading='auto',rasterized=True,**kw)
            ax.set(xlabel='t',ylabel='x',title=title)
            fig.colorbar(im,ax=ax)
        save(fig,out/f'{s}-fields.png')

        fig,axs=plt.subplots(1,3,figsize=(11,3.3),layout='constrained',sharey=True)
        for ax,k in zip(axs,[1,(c.rounds+1)//2,c.rounds]):
            net.load_state_dict(load(d/f'{k-1:03}.pt')['snap'][0])
            pool=uniform(rng(s,k,3),c.pool)
            err=errors(net,torch.tensor(pool,dtype=getattr(torch,c.precision)),c).numpy()
            alpha=rows[k]['alpha']
            pts,_=sample(pool,err,alpha,rng(s,k,4).random(c.n_f),c)
            ax.scatter(pts[:,1],pts[:,0],s=3,c=COLORS[2],alpha=.55,linewidths=0)
            ax.set(xlabel='t',title=f'Round {k} / alpha {alpha}',xlim=(0,1),ylim=(-1,1))
        axs[0].set_ylabel('x')
        save(fig,out/f'{s}-points.png')

        fig,axes=plt.subplots(2,1,figsize=(10,5),layout='constrained',sharex=True)
        for ax,g in zip(axes,'DE'):
            for k in range(c.rounds+1):
                record=json.loads((root/str(s)/g/f'{k:03}.json').read_text())
                for name,v in (record['branches'] or {'warmup':{'loss':record['warmup']}}).items():
                    a=np.array(v['loss'])
                    col={'U':COLORS[0],'A':COLORS[2],'warmup':COLORS[1]}[name]
                    ax.plot(a[:,0],a[:,1:].sum(1),'.-',lw=1,color=col,label=name if k<2 else None)
            ax.set(yscale='log',ylabel=f'{g} training loss')
            ax.legend(ncol=3,fontsize=8)
        axes[1].set_xlabel('All updates, branches restart from the round parent')
        save(fig,out/f'{s}-loss.png')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    plot(p.parse_args().root)
