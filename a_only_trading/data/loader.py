from __future__ import annotations

from pathlib import Path

import pandas as pd


def slug(symbol: str) -> str:
    return symbol.replace("/", "").replace(" ", "_").lower()


class DataLoader:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir).expanduser().resolve()

    def load_ohlcv(self, symbol: str, timeframe: str) -> pd.DataFrame:
        df = self._read(self.data_dir / "ohlcv", f"{slug(symbol)}_{timeframe}")
        return self._parse_bars(df)

    def load_taker_flow(self, symbol: str, timeframe: str) -> pd.DataFrame:
        df = self._read(self.data_dir / "taker_flow", f"{slug(symbol)}_{timeframe}")
        return self._parse_bars(df)

    def _read(self, directory: Path, stem: str) -> pd.DataFrame:
        for suffix in (".parquet", ".csv"):
            path = directory / f"{stem}{suffix}"
            if path.exists():
                if suffix == ".parquet":
                    return pd.read_parquet(path)
                return pd.read_csv(path, low_memory=False)
        raise FileNotFoundError(f"Missing {stem}.csv/parquet under {directory}")

    @staticmethod
    def _parse_bars(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in ("open_time", "close_time"):
            if col in out.columns:
                out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
        return out.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
