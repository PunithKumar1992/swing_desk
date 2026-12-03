"""Loads and saves config.yaml. Every threshold in SwingDesk comes from here."""
from __future__ import annotations

import copy
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"

_cache: dict[str, Any] | None = None
_mtime: float = 0.0
_lock = threading.RLock()


def cfg() -> dict[str, Any]:
    """Return the parsed config, reloading it when the file changes on disk."""
    global _cache, _mtime
    m = CONFIG_PATH.stat().st_mtime
    if _cache is None or m != _mtime:
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            _cache = yaml.safe_load(fh) or {}
        _mtime = m
    return _cache


def get(path: str, default: Any = None) -> Any:
    """Dotted lookup, e.g. get('liquidity.min_price')."""
    node: Any = cfg()
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


@contextmanager
def override(values: dict[str, Any]) -> Iterator[None]:
    """Temporarily change dotted keys (e.g. {'screens.s3_mode': 'exact'}) for an on-the-fly run."""
    global _cache
    with _lock:
        saved = copy.deepcopy(cfg())
        tmp = copy.deepcopy(saved)
        for k, v in values.items():
            node = tmp
            *parents, leaf = k.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = v
        _cache = tmp
        try:
            yield
        finally:
            _cache = saved


def path(key: str) -> Path:
    """Absolute path for an entry in the `paths` section (parent dirs are created)."""
    env = {"db": "SWINGDESK_DB", "user_db": "SWINGDESK_USER_DB"}.get(key)
    p = Path(os.environ[env]) if env and os.environ.get(env) else ROOT / cfg()["paths"][key]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def validate(new: dict[str, Any]) -> list[str]:
    """Return a list of problems; empty means the config is usable."""
    errors: list[str] = []
    required = ["paths", "data", "sources", "liquidity", "rs", "regime", "radar", "screens", "risk", "backtest"]
    for k in required:
        if k not in new or not isinstance(new[k], dict):
            errors.append(f"missing section: {k}")
    if errors:
        return errors
    r = new["regime"]
    if not (r["green_min"] > r["yellow_min"] > r["orange_min"] >= 0):
        errors.append("regime thresholds must satisfy green_min > yellow_min > orange_min >= 0")
    if new["risk"].get("base_risk_pct", 0) <= 0 or new["risk"]["base_risk_pct"] > 10:
        errors.append("risk.base_risk_pct must be between 0 and 10")
    if new["liquidity"].get("min_price", 0) < 0:
        errors.append("liquidity.min_price cannot be negative")
    for k in ("s1_mode", "s2_mode", "s3_mode"):
        if new["screens"].get(k) not in ("exact", "improved"):
            errors.append(f"screens.{k} must be 'exact' or 'improved'")
    return errors


def save(new: dict[str, Any]) -> None:
    """Validate and write config.yaml (keeps a .bak of the previous version)."""
    problems = validate(new)
    if problems:
        raise ValueError("; ".join(problems))
    bak = CONFIG_PATH.with_suffix(".yaml.bak")
    bak.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
        yaml.safe_dump(copy.deepcopy(new), fh, sort_keys=False, allow_unicode=True)
    global _cache
    _cache = None


def save_text(text: str) -> None:
    """Validate and write raw YAML text (keeps your comments). Previous file kept as config.yaml.bak."""
    parsed = yaml.safe_load(text) or {}
    problems = validate(parsed)
    if problems:
        raise ValueError("; ".join(problems))
    bak = CONFIG_PATH.with_suffix(".yaml.bak")
    bak.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    CONFIG_PATH.write_text(text, encoding="utf-8")
    global _cache
    _cache = None


def get_v2(path: str, default: Any = None) -> Any:
    """Typed accessor for the V2 block, e.g. get_v2('gate.risk_mult')."""
    return get("v2." + path, default)
