"""版本标识与常量。禁止仅通过修改版本号来伪装算法版本。"""

KNOWN_VERSIONS = ("v1", "v2", "v3", "v4")
STABLE_VERSION = "v3"
UNKNOWN_SOURCE = "unknown"


def normalize_version(value: str) -> str:
    value = str(value).strip().lower()
    if value in ("", "stable", "default"):
        return STABLE_VERSION
    if value not in KNOWN_VERSIONS:
        raise ValueError(f"未知版本: {value}；可用版本: {', '.join(KNOWN_VERSIONS)}")
    return value
