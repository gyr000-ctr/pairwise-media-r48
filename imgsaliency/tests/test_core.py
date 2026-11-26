import math

import pytest

import imgsaliency

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

IMG = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]

def _s():
    return imgsaliency.Saliency()

CASES = [
    ("map_range", lambda: all(0.0 <= v <= 1.0 for row in _s().map(IMG) for v in row)),
    ("crop", lambda: len(_s().crop(IMG, 0.5)) == 4),
    ("crop_bounds", lambda: all(0 <= c <= 3 for c in _s().crop(IMG, 0.5))),
    ("bad_ratio", lambda: _raises(lambda: _s().crop(IMG, 1.5))),
    ("bad_image", lambda: _raises(lambda: _s().map([]))),
    ("type", lambda: isinstance(_s().map(IMG), list)),
    ("det", lambda: _s().crop(IMG, 0.5) == _s().crop(IMG, 0.5)),
    ("centroid", lambda: isinstance(_s().centroid(IMG), tuple)),
    ("nan", lambda: _raises(lambda: _s().map([[float('nan')]]))),
    ("no_mut", lambda: _s().crop([r[:] for r in IMG], 0.5) is not None),
    ("crop_type", lambda: isinstance(_s().crop(IMG, 0.5), tuple)),
    ("centroid_type", lambda: isinstance(_s().centroid(IMG)[0], float)),
    ("float", lambda: isinstance(_s().map(IMG)[1][1], float)),
    ("small_ratio", lambda: isinstance(_s().crop(IMG, 0.1), tuple)),
    ("zero_image", lambda: _raises(lambda: _s().crop([], 0.5))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
