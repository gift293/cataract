"""统一配置加载：configs/default.yaml 与 configs/vN.yaml 合并。

配置文件使用 JSON 语法（JSON 是 YAML 1.2 的子集），因此既不强制依赖 PyYAML，
又可以被 yaml.safe_load 正常读取。
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _load_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"配置不是合法 JSON，且未安装 PyYAML: {path}") from exc
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"配置文件根节点必须是映射: {path}")
        return data


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(version: str = "default") -> dict:
    """返回合并后的配置字典，其中的 paths 为绝对路径 Path 对象。"""
    cfg = _load_file(CONFIG_DIR / "default.yaml")
    if version and version != "default":
        path = CONFIG_DIR / f"{version}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"版本配置不存在: {path}")
        cfg = _deep_merge(cfg, _load_file(path))
        cfg["version"] = version
    else:
        cfg["version"] = cfg.get("project", {}).get("stable_version", "v3")

    cfg["root"] = PROJECT_ROOT
    cfg["paths_abs"] = {
        key: (PROJECT_ROOT / value).resolve() if not Path(value).is_absolute() else Path(value)
        for key, value in cfg.get("paths", {}).items()
    }
    return cfg


def path(cfg: dict, key: str) -> Path:
    return cfg["paths_abs"][key]


def ensure_layout(cfg: dict) -> None:
    """创建本次运行需要的目录，幂等。"""
    for key in ("raw", "labels", "annotations", "splits", "models", "pretrained",
                "classifier", "detector", "outputs_root", "experiments", "logs", "archive"):
        path(cfg, key).mkdir(parents=True, exist_ok=True)
    for sub in ("images", "comparisons", "numerical", "statistics", "manifests", "reports", "runs"):
        (path(cfg, "outputs_root") / sub).mkdir(parents=True, exist_ok=True)


def available_versions() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("v*.yaml"))
