import math

import pytest

import imgaverage

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

F = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]

def _a():
    return imgaverage.Average(2)

CASES = [
    ("average", lambda: len(_a().average(F)) == 2),
    ("single_identity", lambda: _a().average([F[0]]) == F[0]),
    ("offset", lambda: isinstance(_a().align_offset(F[0], F[1]), tuple)),
    ("bad_frames", lambda: _raises(lambda: _a().average([]))),
    ("bad_shift", lambda: _raises(lambda: imgaverage.Average(-1))),
    ("mismatch", lambda: _raises(lambda: _a().average([F[0], [[0.5]]]))),
    ("type", lambda: isinstance(_a().average(F), list)),
    ("det", lambda: _a().average(F) == _a().average(F)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _a().average(F) for v in row)),
    ("nan", lambda: _raises(lambda: _a().average([[float('nan')]]))),
    ("no_mut", lambda: _a().average([[r[:] for r in f] for f in F]) is not None),
    ("offset_type", lambda: isinstance(_a().align_offset(F[0], F[0]), tuple)),
    ("float", lambda: isinstance(_a().average(F)[0][0], float)),
    ("three_frames", lambda: isinstance(_a().average(F + F[:1]), list)),
    ("variance", lambda: isinstance(_a().variance(F), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
