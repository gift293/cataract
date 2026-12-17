"""多尺度候选融合扩展点。

当前项目尚无经过验证的多尺度融合实现；保留接口，禁止用空实现冒充 V4 算法。
"""
from __future__ import annotations


def fuse(*candidates, **kwargs):
    raise NotImplementedError(
        "多尺度融合尚未实现，不能作为可用算法版本注册。"
    )
