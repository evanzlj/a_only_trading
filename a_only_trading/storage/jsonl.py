from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def _clean(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def write_jsonl(path: str | Path, records: Iterable[dict], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    count = 0
    with path.open(mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({k: _clean(v) for k, v in rec.items()}, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_frame(path: str | Path, df: pd.DataFrame, append: bool = False) -> int:
    if df.empty:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if not append:
            Path(path).write_text("", encoding="utf-8")
        return 0
    return write_jsonl(path, df.to_dict(orient="records"), append=append)
