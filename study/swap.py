"""交换实验的公共动作库。训练完全不加载解析参考解。"""
import time,sys,resource,fcntl
import torch
from src.engine import Trial,restore,snapshot,fingerprint
from src.physics import errors,evaluate
from src.sampling import points,uniform,rng,sample
from src.run import load,write
from .run import config,ROOT


def build(seed):
    c=config('formal')
    assert seed in c.seeds
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    job=Trial(c,seed,'C','cpu')
    dest=ROOT/'swap'/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    lock=(dest/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for k in c.swap_rounds:
        prev=load(ROOT/'formal'/str(seed)/c.swap_parent/f'{k:03}.pt')
        parent=prev['snap']
        ph=fingerprint(parent)
        assert ph==prev['row']['end_hash']
        restore(job.net,job.opt,parent)
        t=time.monotonic()
        pool=uniform(rng(seed,k,c.swap_stream),c.pool)
        draws=rng(seed,k,c.swap_stream+1).random(c.n_f)
        val=job.tensors(points(rng(seed,k,c.swap_stream+2),c.n_val,c))
        p=evaluate(job.net,val,c)
        err=errors(job.net,job.tensor(pool),c).numpy()
        overhead=time.monotonic()-t
        for j,alpha in enumerate([0.]+c.actions):
            path=dest/f'{k:03}-{j}.pt'
            if path.exists():continue
            t=time.monotonic()
            restore(job.net,job.opt,parent)
            assert fingerprint(snapshot(job.net,job.opt))==ph
            z,sampling=sample(pool,err,alpha,draws,c)
            tick=time.monotonic()
            trace=job.train(job.tensor(z),c.steps)
            train=time.monotonic()-tick
            v=evaluate(job.net,val,c)
            r=dict(seed=seed,k=k,alpha=alpha,parent=p,start_hash=ph,val=v,sampling=sampling,
                   steps=c.steps,loss=trace,train_s=train,seconds=time.monotonic()-t,
                   common_s=overhead if j==0 else 0.,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            torch.save(dict(row=r,weights=job.net.state_dict()),path.with_suffix('.part'))
            write(path.with_suffix('.json'),r)
            path.with_suffix('.part').replace(path)
            print(time.strftime('%F %T'),seed,k,alpha,flush=True)
    print('SWAP_OK',seed)


if __name__=='__main__':
    build(int(sys.argv[1]))
