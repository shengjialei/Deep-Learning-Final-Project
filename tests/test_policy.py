import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from src.control import Bandit, decision
from src.sampling import points, rng


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.c = SimpleNamespace(**json.loads(Path('configs/pilot.json').read_text()))

    def test_positive_advantage_can_still_rollback(self):
        # 即使 A 的 J 最低，初值误差越界仍必须拒绝。
        parent = dict(J=1.,ic=.1,bc=.1)
        u = dict(J=1.2,ic=.09,bc=.1)
        a = dict(J=.8,ic=.13,bc=.1)
        winner,valid,reward,scaled = decision(parent,u,a,self.c)
        self.assertEqual((winner,valid),('P',dict(U=False,A=False)))
        self.assertAlmostEqual(reward,np.log(1.5))
        self.assertGreater(scaled,0)

    def test_feedback_changes_action(self):
        policy=Bandit(self.c)
        def pick(draw):
            return np.searchsorted(np.cumsum(policy.state()['prob']),draw)
        self.assertEqual(pick(.5),1)
        policy.update(2,1.)
        self.assertEqual(pick(.5),2)
        self.assertTrue(min(policy.state()['prob'])>=self.c.explore/3)

    def test_stream_isolation(self):
        a=points(rng(1,3,2),32,self.c)
        b=points(rng(1,3,2),32,self.c)
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)
        self.assertFalse(np.array_equal(a[0],points(rng(1,4,2),32,self.c)[0]))
