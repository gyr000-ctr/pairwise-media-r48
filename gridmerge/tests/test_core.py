import math

import pytest

import gridmerge

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _norm(v):
    return math.sqrt(sum(c * c for c in v))

def _g():
    return gridmerge.GridMerge(4, 10)


def _det_check():
    # 同输入多次执行，合并结果必须稳定一致
    a = _g()
    a.add(0, 'wood', 3)
    a.compact()
    b = _g()
    b.add(0, 'wood', 3)
    b.compact()
    return a.slots() == b.slots()


CASES = [
    ("add", lambda: (lambda g: (g.add(0, 'wood', 5), g.count('wood'))[1] == 5)(_g())),
    ("stack_max", lambda: (lambda g: (g.add(0, 'wood', 8), g.add(1, 'wood', 5), g.compact(), g.count('wood'))[3] == 13)(_g())),
    ("slots", lambda: (lambda g: (g.add(0, 'wood', 12), g.compact(), len(g.slots()))[2] <= 3)(_g())),
    ("compact_det", lambda: _det_check()),
    ("bad_slots", lambda: _raises(lambda: gridmerge.GridMerge(0, 10))),
    ("bad_stack", lambda: _raises(lambda: gridmerge.GridMerge(4, 0))),
    ("bad_slot", lambda: _raises(lambda: _g().add(9, 'wood', 1))),
    ("bad_n", lambda: _raises(lambda: _g().add(0, 'wood', 0))),
    ("count_type", lambda: isinstance(_g().count('wood'), int)),
    ("slots_type", lambda: isinstance(_g().slots(), list)),
    ("no_mut", lambda: _g().compact() is not None),
    ("float", lambda: isinstance(_g().count('x'), int)),
    ("empty_slots", lambda: _g().slots() == []),
    ("two_items", lambda: (lambda g: (g.add(0, 'a', 1), g.add(1, 'b', 2), len(g.slots()))[2] == 2)(_g())),
    ("remove", lambda: (lambda g: (g.add(0, 'a', 1), g.remove(0), g.count('a'))[2] == 0)(_g())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
