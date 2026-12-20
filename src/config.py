"""Configuration loader and leakage taxonomy constants."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Columns that MUST NEVER appear in the model feature matrix.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "Date",
        "ItemCode",
        "Quantity",
        "SalesAmount",
        "CostAmount",
        "UnitPrice",
        "UnitCost",
        "UnitPrice_capped",
        "UnitCost_capped",
        "margin",
        "margin_pct",
        "margin_capped",
        "sales_err",
        "cost_err",
        "profit",
        "y",
    }
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else REPO_ROOT / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(rel_or_abs: str | Path, base: Path | None = None) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (base if base is not None else REPO_ROOT) / p
