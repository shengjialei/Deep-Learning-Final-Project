import numpy as np


def rng(seed, k, stream):
    # 随机流按种子、轮次和用途独立派生，分支执行顺序不会改变抽样。
    return np.random.default_rng([seed, k, stream])


def uniform(g, n):
    return g.random((n, 2))*[2, 1] - [1, 0]


def points(g, n, c):
    ic = uniform(g, c.n_ic)
    ic[:, 1] = 0
    bc = uniform(g, c.n_bc)
    bc[:, 0] = np.tile([-1, 1], c.n_bc//2)
    return uniform(g, n), ic, bc


def sample(pool, err, alpha, draws, c):
    # 同一候选池、同一组分位数，有放回逆 CDF 抽样。beta=1 对应 RAD。
    w = (np.abs(err)+c.eps)**c.beta
    p = (1-alpha)/len(w) + alpha*w/w.sum()
    cdf = np.cumsum(p)
    cdf[-1] = 1.
    idx = np.searchsorted(cdf, draws, side='right')
    z = pool[idx]
    bins = np.histogram2d(*z.T, bins=16, range=[[-1, 1], [0, 1]])[0]
    stats = dict(ess=float(1/(p@p)), distinct=len(np.unique(idx)),
                 coverage=float((bins>0).mean()))
    return z, stats
