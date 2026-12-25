import unittest,torch
from study.run import config,clean
from study.protocol import advance
from study.scores import choose
from src.engine import Trial


class Study(unittest.TestCase):
    def test_equivalent(self):
        c=config('smoke')
        torch.use_deterministic_algorithms(True)
        for g in 'ABCDE':
            a=Trial(c,42,g,'cpu')
            b=Trial(c,42,g,'cpu')
            for k in range(3):
                v=a.run_round(k)
                w,_=advance(b,k,0)
                for key in ['end_hash','cost','chosen','branches','before','after','reward']:
                    self.assertEqual(clean(v.get(key)),clean(w.get(key)))

    def test_reward(self):
        c=config('smoke')
        x=lambda v:dict(f=v*v,ic=0.,bc=0.)
        for p,u,a,st,win in [(1,2,1.01,0,'P'),(1,2,1.01,2,'A'),(1,.6,.7,0,'U'),(1,.8,.5,0,'A')]:
            pick,_,r,y=choose('F',x(p),x(u),x(a),c,st)
            self.assertEqual(pick,win)
            self.assertEqual(y>0,a<min(p,u))

    def test_nomemory(self):
        c=config('smoke')
        a,b=[Trial(c,1,g,'cpu') for g in 'FG']
        for k in range(3):
            v,_=advance(a,k,0)
            w,_=advance(b,k,0)
            if k<2:self.assertEqual(v['end_hash'],w['end_hash'])
            if k==2:
                self.assertEqual(w['before']['N'],[0]*3)
                self.assertGreater(sum(v['before']['N']),0)
