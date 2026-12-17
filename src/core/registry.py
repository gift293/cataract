"""算法注册表：版本 -> 定位器/配置，集中管理，禁止复制整份主程序。"""
from __future__ import annotations

from .config import load_config
from .version import normalize_version

_DETECTORS = {
    "v1": ("src.localization.v1", "detect"),
    "v2": ("src.localization.v2", "detect"),
    "v3": ("src.localization.pupil", "detect"),
}


def get_version_config(version: str) -> dict:
    version = normalize_version(version)
    cfg = load_config(version)
    if not cfg.get("available", False):
        raise RuntimeError(
            f"{version} 源码或参数不可用：{cfg.get('description', '')}。"
            "禁止将其它版本结果标记为该版本。"
        )
    return cfg


def get_detector(version: str):
    """按版本返回真实定位函数；v4 等不可用版本直接报错。"""
    cfg = get_version_config(version)
    key = cfg.get("localization")
    if key not in _DETECTORS:
        raise RuntimeError(f"版本 {version} 没有已注册的定位实现: {key}")
    module_name, func_name = _DETECTORS[key]
    module = __import__(module_name, fromlist=[func_name])
    return getattr(module, func_name)


def list_versions() -> dict:
    result = {}
    for version in ("v1", "v2", "v3", "v4"):
        cfg = load_config(version)
        result[version] = {
            "available": bool(cfg.get("available", False)),
            "algorithm": cfg.get("algorithm", "unknown"),
            "description": cfg.get("description", ""),
            "source": cfg.get("source", ""),
        }
    return result
