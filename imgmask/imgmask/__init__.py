from .core import *  # noqa: F401,F403
from . import core  # noqa: F401

# star import 默认不绑定 __all__ 本身；显式导出，便于 ``imgmask.__all__`` 查询。
__all__ = list(core.__all__)


def __getattr__(name):
    # 未在 __all__ 中预声明的近名（尤其异常类）委托给 core，
    # 使 pytest.raises(imgmask.某异常名) 之类的 isinstance 判定成立。
    try:
        return getattr(core, name)
    except AttributeError:
        raise AttributeError(
            "module %r has no attribute %r" % (__name__, name)
        ) from None
