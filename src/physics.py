"""黏性 Burgers 方程。模型接收原始 (x,t)，归一化在计算图内。"""
import torch
from torch import nn


class PINN(nn.Module):
    def __init__(self, c):
        super().__init__()
        layers = []
        n = 2
        for _ in range(c.depth):
            layers.extend([nn.Linear(n, c.width), nn.Tanh()])
            n = c.width
        self.net = nn.Sequential(*layers, nn.Linear(n, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, z):
        return self.net(torch.stack((z[:, 0], 2*z[:, 1]-1), 1)).squeeze(1)


def residual(model, z, nu, train=False):
    # 验证时也需要对输入求导，只有训练才对二阶导再反传到参数。
    z = z.detach().requires_grad_(True)
    u = model(z)
    du = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
    ux, ut = du.unbind(1)
    uxx = torch.autograd.grad(ux.sum(), z, create_graph=train)[0][:, 0]
    r = ut + u*ux - nu*uxx
    return r if train else r.detach()


def errors(model, z, c):
    return torch.cat([residual(model, x, c.nu) for x in z.split(c.chunk)])


def conditions(model, ic, bc):
    li = (model(ic) + torch.sin(torch.pi * ic[:, 0])).square().mean()
    lb = model(bc).square().mean()
    return li, lb


def evaluate(model, data, c):
    z, ic, bc = data
    r = errors(model, z, c)
    with torch.no_grad():
        li, lb = conditions(model, ic, bc)
        f = r.square().mean()
        return dict(f=f.item(), ic=li.item(), bc=lb.item(), J=(f+li+lb).item(),
                    max_r=r.abs().max().item(), p99=torch.quantile(r.abs(), .99).item())
