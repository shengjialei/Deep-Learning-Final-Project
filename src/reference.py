"""只用于测试和训练结束后的离线评价。"""
import numpy as np
from scipy.special import roots_hermite


def cole_hopf(x, t, nu, order=256):
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    q, w = roots_hermite(order)
    q, w = q[w > 0], w[w > 0]
    out = np.empty(x.size)
    for i in range(0, x.size, 1024):
        sl = slice(i, i+1024)
        X, T = x.ravel()[sl, None], t.ravel()[sl, None]
        phase = np.pi * (X - 2*np.sqrt(nu*T)*q)
        # 按行减最大指数，防止小黏性下积分的分子分母同时溢出。
        logw = np.log(w) - np.cos(phase)/(2*np.pi*nu)
        a = np.exp(logw - logw.max(axis=1, keepdims=True))
        out[sl] = -(np.sin(phase)*a).sum(1)/a.sum(1)
    return np.where(t == 0, -np.sin(np.pi*x), out.reshape(x.shape))


def grid(c):
    x = np.linspace(-1, 1, c.nx)
    t = np.linspace(0, 1, c.nt)
    X, T = np.meshgrid(x, t)
    ref = cole_hopf(X, T, c.nu)
    check = cole_hopf(X, T, c.nu, 512)
    diff = np.max(np.abs(ref-check))
    if diff > 1e-9:
        raise ArithmeticError(f'参考解未收敛 {diff:g}')
    return X, T, check, float(diff)
