from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    root: Path
    raw: dict[str, Any]

    @property
    def data_dir(self) -> Path:
        return (self.root / self.raw.get("data_dir", "data")).resolve()

    @property
    def state_dir(self) -> Path:
        return (self.root / self.raw.get("state_dir", "state")).resolve()

    @property
    def symbols(self) -> list[str]:
        return list(self.raw.get("symbols", []))

    @property
    def one_way_cost(self) -> float:
        return float(self.raw.get("cost", {}).get("one_way", 0.0009))

    @property
    def strategies(self) -> list[dict[str, Any]]:
        return [s for s in self.raw.get("paper_strategies", []) if s.get("enabled", True)]

    def radar_profile(self, symbol: str) -> dict[str, Any]:
        profiles = self.raw.get("radar_profiles", {})
        if symbol not in profiles:
            raise KeyError(f"No radar profile configured for {symbol}")
        return dict(profiles[symbol])


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return AppConfig(root=config_path.parent.parent, raw=raw)
