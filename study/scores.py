"""版本化的纯物理评分和决策，无参考解依赖。"""
import math
from src.control import decision


def score(g,v,c):
    if g not in 'FG':
        return v['J']
    return math.sqrt(v['f']) + c.ic_weight*math.sqrt(v['ic']) + math.sqrt(v['bc'])


def choose(g,p,u,a,c,streak=0):
    if g not in 'FG':
        return decision(p,u,a,c)
    P,U,A=[score(g,v,c) for v in (p,u,a)]
    # 两轮连续回退后允许有限非单调步。该计数属于接受规则，G 同样保留。
    limit=P*(1+c.relax if streak>=c.wait else 1.)
    valid={'U':U<limit,'A':A<limit}
    best='U' if U<=A else 'A'
    winner=best if valid[best] else 'P'
    # 对父模型及均匀控制的最小对数改善，容差步不能获得正向奖励。
    raw=math.log((min(U,P)+c.eps)/(A+c.eps))
    assert raw<=0 or winner=='A'
    return winner,valid,raw,math.tanh(raw/c.reward_scale)
