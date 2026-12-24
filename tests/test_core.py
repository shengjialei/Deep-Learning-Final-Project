import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.integrate import quad
import torch
from src.engine import Trial, fingerprint, snapshot, restore
from src.physics import residual, conditions
from src.control import Bandit, decision
from src.reference import cole_hopf
from src.sampling import sample
from src.run import execute, load


class Core(unittest.TestCase):
    def setUp(self):
        self.c = SimpleNamespace(**json.loads(Path('configs/debug.json').read_text()))
        torch.set_default_dtype(torch.float64)
        torch.use_deterministic_algorithms(True)

    def test_manufactured_derivatives(self):
        z = torch.tensor([[-.2,.1],[.4,.9],[.9,.3]])
        x,t = z.T
        a = torch.tensor(1.23, requires_grad=True)
        f = lambda z: a*z[:,0]**3+z[:,1]**2
        r = residual(f,z,self.c.nu,True)
        exact = 2*t+f(z)*3*a*x**2-self.c.nu*6*a*x
        torch.testing.assert_close(r,exact)
        torch.testing.assert_close(torch.autograd.grad(r.sum(),a)[0],
                                   torch.autograd.grad(exact.sum(),a)[0])

    def test_exact_pde(self):
        z = torch.tensor([[.1,.2],[-.1,.7],[0.,.5]])
        nu = self.c.nu
        u = lambda z: -.2*torch.tanh(.2*z[:,0]/(2*nu))
        self.assertLess(residual(u,z,nu).abs().max().item(),1e-12)

    def test_conditions(self):
        trial = Trial(self.c,1,'A','cpu')
        ic,bc = trial.ic,trial.bc
        self.assertTrue((ic[:,1]==0).all() and (bc[:,0].abs()==1).all())
        li,lb = conditions(lambda z:-torch.sin(np.pi*z[:,0]),ic,bc)
        self.assertLess(float(li+lb),1e-28)

    def test_reference(self):
        nu = self.c.nu
        x,t = np.meshgrid(np.linspace(-1,1,101),np.linspace(0,1,21))
        u = cole_hopf(x,t,nu)
        self.assertLess(abs(u-cole_hopf(x,t,nu,512)).max(),1e-10)
        self.assertLess(abs(u+u[:,::-1]).max(),1e-12)
        self.assertLess(abs(u[:,[0,-1]]).max(),1e-12)
        np.testing.assert_allclose(u[0],-np.sin(np.pi*x[0]),atol=1e-14)
        for x,t in [(.004,.95),(-.01,.6),(.21,.5),(.8,.05)]:
            phase = lambda q: np.pi*(x-2*np.sqrt(nu*t)*q)
            weight = lambda q: np.exp(-q*q-np.cos(phase(q))/(2*np.pi*nu))
            integ = lambda f: quad(f,-18,18,epsabs=1e-40,epsrel=1e-12,points=[0])[0]
            ref = -integ(lambda q: np.sin(phase(q))*weight(q))/integ(weight)
            self.assertAlmostEqual(float(cole_hopf(x,t,nu)),ref,places=10)

    def test_rad(self):
        pool = np.array([[-.5,.2],[.5,.2]])
        _,s = sample(pool,np.array([1.,3.]),.5,np.array([.1,.9]),self.c)
        self.assertAlmostEqual(s['ess'],1/(.375**2+.625**2))

    def test_bandit(self):
        b = Bandit(self.c)
        b.update(1,.3)
        self.assertGreater(b.state()['prob'][1],1/3)
        b.update(0,-.2)
        self.assertAlmostEqual(b.S[1],.3*self.c.rho)
        self.assertAlmostEqual(b.N[1],self.c.rho)
        self.assertAlmostEqual(sum(b.state()['prob']),1)

    def test_reject(self):
        m = lambda v: dict(J=v,ic=.1,bc=.1)
        self.assertEqual(decision(m(1),m(2),m(1.2),self.c)[0],'P')
        self.assertEqual(decision(m(1),m(.9),m(.8),self.c)[0],'A')
        self.c.min_gain = 1
        job = Trial(self.c,2,'D','cpu')
        job.run_round(0)
        old = fingerprint(snapshot(job.net,job.opt))
        r = job.run_round(1)
        self.assertEqual(r['chosen'],'P')
        self.assertEqual(old,r['end_hash'])
        self.assertEqual(job.cost,140)
        self.assertEqual(sum(r['after']['N']),1.)

    def test_reproduce_resume_and_reset(self):
        c = self.c
        with tempfile.TemporaryDirectory(dir='tmp') as d:
            a,b = Path(d)/'a', Path(d)/'b'
            execute(c,7,'D',a,'cpu')
            execute(c,7,'D',b,'cpu',stop=1)
            execute(c,7,'D',b,'cpu',resume=True)
            execute(c,7,'D',b,'cpu',replay=2)
            execute(c,7,'E',a,'cpu')
            def row(d,g,k):
                return load(d/'7'/g/f'{k:03}.pt')['row']
            for k in range(4):
                self.assertEqual(row(a,'D',k)['end_hash'],row(b,'D',k)['end_hash'])
            self.assertEqual(row(a,'E',1)['end_hash'],row(a,'D',1)['end_hash'])
            self.assertEqual(row(a,'E',2)['before']['N'],[0,0,0])
            self.assertEqual(row(a,'D',2)['before'],row(a,'D',1)['after'])
