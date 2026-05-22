from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import AppConfig
from .data.loader import DataLoader
from .playbooks.first_fish import from_strategy, run_first_fish
from .radar.a_only import detect_a_only
from .radar.features import build_feature_table
from .storage.jsonl import write_frame


def replay(config: AppConfig, feature_cache: str | None = None) -> dict:
    config.state_dir.mkdir(parents=True, exist_ok=True)
    dl = DataLoader(config.data_dir)

    all_events = []
    all_orders = []
    all_trades = []
    summary = {"symbols": {}, "strategies": {}}

    for symbol in config.symbols:
        if feature_cache:
            features = pd.read_parquet(Path(feature_cache).expanduser().resolve())
            ohlcv = features[["open_time", "open", "high", "low", "close", "volume"]].copy()
        else:
            ohlcv = dl.load_ohlcv(symbol, "15m")
            ohlcv_4h = dl.load_ohlcv(symbol, "4h")
            taker_flow = dl.load_taker_flow(symbol, "15m")
            features = build_feature_table(ohlcv, ohlcv_4h, taker_flow)

        profile = config.radar_profile(symbol)
        signals = detect_a_only(features, profile)
        summary["symbols"][symbol] = {
            "bars": int(len(ohlcv)),
            "a_only_signals": int(len(signals)),
            "first_bar": ohlcv["open_time"].min().isoformat() if len(ohlcv) else None,
            "last_bar": ohlcv["open_time"].max().isoformat() if len(ohlcv) else None,
        }

        for strategy in config.strategies:
            if strategy["symbol"] != symbol:
                continue
            cfg = from_strategy(strategy, config.one_way_cost)
            events, orders, trades = run_first_fish(signals, ohlcv, cfg)
            all_events.append(events)
            all_orders.append(orders)
            all_trades.append(trades)
            summary["strategies"][cfg.name] = _summarize(events, orders, trades)

    events_df = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    orders_df = pd.concat(all_orders, ignore_index=True) if all_orders else pd.DataFrame()
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

    write_frame(config.state_dir / "paper_events.jsonl", events_df)
    write_frame(config.state_dir / "paper_orders.jsonl", orders_df)
    write_frame(config.state_dir / "paper_trades.jsonl", trades_df)
    (config.state_dir / "latest_state.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _summarize(events: pd.DataFrame, orders: pd.DataFrame, trades: pd.DataFrame) -> dict:
    trade_rows = trades[trades.get("trade_status", pd.Series(dtype=str)).eq("trade")] if not trades.empty else pd.DataFrame()
    if trade_rows.empty:
        return {"signals_seen": int(len(events)), "orders": int(len(orders)), "trades": 0}
    target_first = trade_rows["outcome"].eq("target_first").mean() * 100
    stop_first = trade_rows["outcome"].eq("stop_first").mean() * 100
    return {
        "signals_seen": int(len(events)),
        "orders": int(len(orders)),
        "trades": int(len(trade_rows)),
        "target_first_pct": round(float(target_first), 3),
        "stop_first_pct": round(float(stop_first), 3),
        "mean_adj_r": round(float(trade_rows["adj_r"].mean()), 6),
        "median_adj_r": round(float(trade_rows["adj_r"].median()), 6),
    }
