import math

import pytest

import imgmask

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

M = [[1.0, 0.0], [0.0, 1.0]]
FG = [[1.0, 1.0], [1.0, 1.0]]
BG = [[0.0, 0.0], [0.0, 0.0]]

def _m():
    return imgmask.Mask()

CASES = [
    ("binary", lambda: _m().feather(M, 0) == M),
    ("feather_range", lambda: all(0.0 <= v <= 1.0 for row in _m().feather(M, 1) for v in row)),
    ("composite", lambda: abs(_m().composite(FG, BG, M)[0][0] - 1.0) < 1e-12),
    ("composite_bg", lambda: abs(_m().composite(FG, BG, M)[0][1]) < 1e-12),
    ("bad_radius", lambda: _raises(lambda: _m().feather(M, -1))),
    ("bad_size", lambda: _raises(lambda: _m().composite(FG, BG, [[1.0]]))),
    ("empty", lambda: _raises(lambda: _m().feather([], 1))),
    ("type", lambda: isinstance(_m().feather(M, 1), list)),
    ("det", lambda: _m().feather(M, 1) == _m().feather(M, 1)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _m().composite(FG, BG, M) for v in row)),
    ("nan", lambda: _raises(lambda: _m().feather([[float('nan')]], 1))),
    ("no_mut", lambda: _m().composite([r[:] for r in FG], [r[:] for r in BG], [r[:] for r in M]) is not None),
    ("half", lambda: isinstance(_m().feather(M, 2), list)),
    ("comp_type", lambda: isinstance(_m().composite(FG, BG, M), list)),
    ("float", lambda: isinstance(_m().composite(FG, BG, M)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
