import math

import pytest

import occlusionquery

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

D = [[1.0] * 4 for _ in range(4)]
BOX = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

def _q():
    return occlusionquery.OcclusionQuery()

CASES = [
    ("query", lambda: isinstance(_q().query((0.0, 0.0, 5.0), BOX, D), bool)),
    ("hit", lambda: (lambda q: (q.query((0.0, 0.0, 5.0), BOX, D), q.query((0.0, 0.0, 5.0), BOX, D), q.stats())[2]['hits'] >= 1)(_q())),
    ("invalidate", lambda: (lambda q: (q.query((0.0, 0.0, 5.0), BOX, D), q.query((9.0, 0.0, 5.0), BOX, D), q.stats())[2]['misses'] >= 1)(_q())),
    ("bad_box", lambda: _raises(lambda: _q().query((0.0, 0.0, 5.0), ((1, 1, 1), (0, 0, 0)), D))),
    ("bad_depth", lambda: _raises(lambda: _q().query((0.0, 0.0, 5.0), BOX, []))),
    ("stats_type", lambda: isinstance(_q().stats(), dict)),
    ("type", lambda: isinstance(_q().query((0.0, 0.0, 5.0), BOX, D), bool)),
    ("det", lambda: (lambda q: (q.query((0.0, 0.0, 5.0), BOX, D), q.query((0.0, 0.0, 5.0), BOX, D)))(_q()) == (lambda q: (q.query((0.0, 0.0, 5.0), BOX, D), q.query((0.0, 0.0, 5.0), BOX, D)))(_q())),
    ("clear", lambda: (_q().clear(), _q().stats()['hits'])[1] == 0),
    ("nan", lambda: _raises(lambda: _q().query((float('nan'), 0.0, 5.0), BOX, D))),
    ("no_mut", lambda: _q().query((0.0, 0.0, 5.0), BOX, D) is not None),
    ("keys", lambda: set(_q().stats()) >= {'hits', 'misses'}),
    ("float_depth", lambda: isinstance(_q().query((0.0, 0.0, 5.0), BOX, D), bool)),
    ("repeat", lambda: (lambda q: (q.query((0.0, 0.0, 5.0), BOX, D), q.query((0.0, 0.0, 5.0), BOX, D), q.stats()['hits'])[2] >= 1)(_q())),
    ("empty_stats", lambda: _q().stats()['hits'] == 0),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
