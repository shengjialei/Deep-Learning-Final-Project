"""分支训练与一次外层决策，完全不读取参考解。"""
import copy
import hashlib
import math
import time
import numpy as np
import torch
from .physics import PINN, conditions, residual, errors, evaluate
from .sampling import rng, uniform, points, sample
from .control import Bandit, decision


def snapshot(model, optimizer):
    # 仅取 state_dict 仍与原 tensor 共享存储，需要深拷贝。
    return copy.deepcopy((model.state_dict(), optimizer.state_dict()))


def restore(model, optimizer, snap):
    model.load_state_dict(snap[0])
    optimizer.load_state_dict(copy.deepcopy(snap[1]))


def fingerprint(snap):
    h = hashlib.sha256()
    def add(x):
        if isinstance(x, torch.Tensor):
            h.update(x.detach().cpu().numpy().tobytes())
        elif isinstance(x, dict):
            for key in x:
                add(key)
                add(x[key])
        elif isinstance(x, (tuple, list)):
            for v in x:
                add(v)
        else:
            h.update(repr(x).encode())
    add(snap)
    return h.hexdigest()


class Trial:
    def __init__(self, c, seed, group, device):
        self.c, self.seed, self.group, self.device = c, seed, group, device
        torch.manual_seed(seed)
        self.dtype = getattr(torch, c.precision)
        torch.set_default_dtype(self.dtype)
        self.net = PINN(c).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c.lr, foreach=False)
        self.z0, self.ic, self.bc = self.tensors(points(rng(seed, 0, 1), c.n_f, c))
        self.policy = Bandit(c)
        self.cost = 0

    def tensor(self, x):
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def tensors(self, arrays):
        return tuple(map(self.tensor, arrays))

    def sync(self):
        if self.device == 'cuda':
            torch.cuda.synchronize()

    def train(self, z, count):
        c = self.c
        history = []
        for i in range(1, count+1):
            self.opt.zero_grad(set_to_none=True)
            f = residual(self.net, z, c.nu, True).square().mean()
            ic, bc = conditions(self.net, self.ic, self.bc)
            loss = f + ic + bc
            loss.backward()
            self.opt.step()
            self.cost += 1
            if i == 1 or i % c.log_every == 0 or i == count:
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f'nonfinite training at step {self.cost}')
                history.append([self.cost, f.item(), ic.item(), bc.item()])
        return history

    def run_round(self, k):
        c, g, seed = self.c, self.group, self.seed
        self.sync()
        start = time.perf_counter()
        row = dict(k=k, group=g, seed=seed, branches={})
        if k == 0:
            row['initial_hash'] = fingerprint(snapshot(self.net, self.opt))
            row['warmup'] = self.train(self.z0, c.pretrain)
            row['chosen'] = 'pretrain'
        else:
            dual = g in 'DE'
            val = self.tensors(points(rng(seed,k,2), c.n_val, c))
            pool = uniform(rng(seed,k,3), c.pool)
            draws = rng(seed,k,4).random(c.n_f)
            e = np.zeros(c.pool)
            if g in 'CDE':
                e = errors(self.net, self.tensor(pool), c).cpu().numpy()
                row['pool_mse'] = float(np.mean(e**2))
            if dual:
                parent = snapshot(self.net, self.opt)
                row['parent'] = evaluate(self.net, val, c)
                # E 的唯一干预为清空跨轮收益和次数，其他决策完全相同。
                if g == 'E':
                    self.policy = Bandit(c)
                row['before'] = self.policy.state()
                u = float(rng(seed,k,5).random())
                j = int(np.searchsorted(np.cumsum(row['before']['prob']), u))
                row.update(draw=u, action=j, alpha=c.actions[j])
                options = [('U',0.), ('A',c.actions[j])]
                snaps = {'P':parent}
            else:
                options = [(g, c.rad if g == 'C' else 0.)]

            for label, alpha in options:
                if dual:
                    restore(self.net, self.opt, parent)
                record = dict(alpha=alpha, start_hash=fingerprint(snapshot(self.net, self.opt)))
                if g == 'A':
                    z = self.z0
                else:
                    a, record['sampling'] = sample(pool, e, alpha, draws, c)
                    z = self.tensor(a)
                self.sync()
                tick = time.perf_counter()
                count = c.steps if dual else 2*c.steps
                record['loss'] = self.train(z, count)
                self.sync()
                record.update(train_s=time.perf_counter()-tick, steps=count)
                record['val'] = evaluate(self.net, val, c)
                if not all(map(math.isfinite, record['val'].values())):
                    raise FloatingPointError('nonfinite validation')
                row['branches'][label] = record
                if dual:
                    snaps[label] = snapshot(self.net, self.opt)

            if dual:
                U, A = row['branches'].values()
                assert U['start_hash'] == A['start_hash'] == fingerprint(parent)
                choice, valid, raw, scaled = decision(row['parent'], U['val'], A['val'], c)
                restore(self.net, self.opt, snaps[choice])
                self.policy.update(j, scaled)
                row.update(chosen=choice, valid=valid, reward=raw, scaled=scaled,
                           after=self.policy.state())
            else:
                row['chosen'] = g
        assert self.cost == c.pretrain+2*k*c.steps
        self.sync()
        row.update(cost=self.cost, seconds=time.perf_counter()-start,
                   end_hash=fingerprint(snapshot(self.net, self.opt)))
        return row
