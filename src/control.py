import numpy as np


class Bandit:
    def __init__(self, c, state=None):
        self.c = c
        n = len(c.actions)
        self.S = np.zeros(n) if state is None else np.array(state['S'])
        self.N = np.zeros(n) if state is None else np.array(state['N'])

    def state(self):
        c = self.c
        q = self.S/(self.N+c.prior)
        w = np.exp((q-q.max())/c.temp)
        p = (1-c.explore)*w/w.sum()+c.explore/len(q)
        return dict(S=self.S.tolist(), N=self.N.tolist(), Q=q.tolist(), prob=p.tolist())

    def update(self, index, gain):
        # 即使网络回退，两个有效试验的相对收益仍然是可用的经验。
        self.S *= self.c.rho
        self.N *= self.c.rho
        self.S[index] += gain
        self.N[index] += 1


def decision(parent, u, a, c):
    # 先检验相对父版本的有效性，再在合格候选间择优。
    def qualify(v):
        ok = v['J'] < (1-c.min_gain)*parent['J']
        return ok and all(v[j] <= (1+c.guard_rel)*parent[j]+c.guard_abs
                          for j in ('ic','bc'))
    raw = float(np.log((u['J']+c.eps)/(a['J']+c.eps)))
    valid = {k:qualify(v) for k,v in [('U',u), ('A',a)]}
    scores = {k:v['J'] for k,v in [('U',u), ('A',a)] if valid[k]}
    win = min(scores, key=scores.get) if scores else 'P'
    return win, valid, raw, float(np.tanh(raw/c.reward_scale))
