"""只用发布的轻量记录复核控制器决策、交换期望和统计表，不加载模型。"""
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from src.control import Bandit
from src.sampling import rng
from . import stats
from .run import config
from .scores import choose

DATA = Path('results')


def rows(name):
    with (DATA / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def compare(a, b):
    try:
        x, y = float(a), float(b)
    except ValueError:
        assert a == b, (a, b)
    else:
        assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def decisions(c):
    records = {}
    with (DATA / 'decisions.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            key = (r['seed'], r['group'], r['k'])
            assert key not in records
            records[key] = r
    assert len(records) == 768
    for s in c.seeds:
        for g in 'DEFG':
            policy, streak, parent = Bandit(c), 0, None
            for k in range(1, c.rounds + 1):
                r = records[s, g, k]
                if g in 'EG':
                    policy = Bandit(c)
                state = policy.state()
                for name, value in state.items():
                    np.testing.assert_allclose(value, r['before'][name], atol=1e-12)
                draw = rng(s, k, 5).random()
                action = int(np.searchsorted(np.cumsum(state['prob']), draw))
                assert draw == r['draw'] and action == r['action']
                assert c.actions[action] == r['alpha'] and streak == r['streak_before']
                assert parent is None or r['start_hash'] == parent
                u, a = (r['branches'][key] for key in ('U', 'A'))
                assert all(b['start_hash'] == r['start_hash'] and b['steps'] == c.steps
                           for b in (u, a))
                win, valid, raw, gain = choose(g, r['parent'], u['val'], a['val'], c, streak)
                assert win == r['chosen'] and valid == r['valid']
                compare(raw, r['reward'])
                compare(gain, r['scaled'])
                policy.update(action, gain)
                for name, value in policy.state().items():
                    np.testing.assert_allclose(value, r['after'][name], atol=1e-12)
                streak = streak + 1 if win == 'P' else 0
                parent = r['end_hash']
                assert win != 'P' or parent == r['start_hash']
                assert r['cost'] == c.pretrain + 2*k*c.steps
    return records


def exchange(c, records):
    # 同一父版的四个候选已经评测过，分别用三个阶段的概率重新加权。
    actions = rows('swap_actions')
    assert len(actions) == 96
    lookup = {(int(r['seed']), int(r['k']), float(r['alpha'])): r for r in actions}
    expected = rows('swap_expectation')
    assert len(expected) == 288
    for r in expected:
        s, k, v = (int(r[name]) for name in ('seed', 'k', 'version'))
        source = s if r['mode'] == 'same' else s ^ 1
        assert source == int(r['source'])
        prob = records[source, r['group'], v]['after']['prob'] if v else [1/3]*3
        np.testing.assert_allclose(prob, [float(r[f'p{i}']) for i in range(3)])
        u, *arms = [lookup[s, k, a] for a in [0.] + c.actions]
        for key, field, pfield in [('l2_gain', 'l2', 'parent_l2'), ('J_gain', 'J', 'parent_J')]:
            values = [math.log(float(a[pfield])/float(a[field])) for a in arms]
            compare(np.dot(prob, values), r[key])
        quality = [float(a['l2']) < min(float(u['l2']), float(u['parent_l2'])) for a in arms]
        compare(np.dot(prob, quality), r['quality'])


def main():
    if not __debug__:
        raise RuntimeError('请勿使用 python -O')
    c = config('formal')
    exchange(c, decisions(c))
    # 临时输出与 runs/study 完全隔离。逐字段比较，允许浮点末位差异。
    previous = stats.OUT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stats.OUT = Path(tmp)
            for path in [*sorted((DATA/'records').glob('*.json')), DATA/'swap_expectation.csv']:
                shutil.copyfile(path, stats.OUT/path.name)
            stats.main()
            stats.exchange()
            for name in ('final', 'trajectory', 'policy', 'branches', 'stats', 'paired',
                         'differences', 'swap_stats', 'swap_differences', 'swap_seed'):
                for x, y in zip(stats.read(name), rows(name), strict=True):
                    assert x.keys() == y.keys()
                    for key in x:
                        compare(x[key], y[key])
    finally:
        stats.OUT = previous
    print('RELEASE_OK 56 runs, 768 decisions, 96 actions, 288 expectations, 10 CSVs')


if __name__ == '__main__':
    main()
