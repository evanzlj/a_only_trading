from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FirstFishConfig:
    name: str
    setup_window_bars: int
    max_trade_bars: int
    stop: str
    target: str
    flow_gate: str
    regime_gate: str
    role: str
    mode: str
    one_way_cost: float
    allowed_sides: tuple[int, ...] | None = None


def from_strategy(strategy: dict[str, Any], one_way_cost: float) -> FirstFishConfig:
    return FirstFishConfig(
        name=strategy["name"],
        setup_window_bars=int(strategy["setup_window_bars"]),
        max_trade_bars=int(strategy["max_trade_bars"]),
        stop=strategy["stop"],
        target=strategy["target"],
        flow_gate=strategy["flow_gate"],
        regime_gate=strategy["regime_gate"],
        role=strategy.get("role", ""),
        mode=strategy.get("mode", "paper"),
        one_way_cost=one_way_cost,
        allowed_sides=tuple(int(s) for s in strategy["allowed_sides"]) if "allowed_sides" in strategy else None,
    )


def run_first_fish(signals: pd.DataFrame, ohlcv: pd.DataFrame, cfg: FirstFishConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    events: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    for _, signal in signals.iterrows():
        base = _base(signal, cfg)
        if cfg.allowed_sides is not None and int(signal["side"]) not in cfg.allowed_sides:
            events.append({**base, "event": "signal_filtered", "reason": "side_gate"})
            continue
        if not _flow_gate_ok(signal, cfg.flow_gate):
            events.append({**base, "event": "signal_filtered", "reason": "flow_gate"})
            continue
        if not _regime_gate_ok(signal, cfg.regime_gate):
            events.append({**base, "event": "signal_filtered", "reason": "regime_gate"})
            continue

        support = float(signal["support_4h"])
        resistance = float(signal["resistance_4h"])
        width = resistance - support
        if not np.isfinite(width) or width <= 0:
            events.append({**base, "event": "signal_rejected", "reason": "bad_structure"})
            continue

        signal_i = int(signal["idx"])
        deadline_i = min(signal_i + cfg.setup_window_bars, int(signal["next_signal_idx"]) - 1, len(ohlcv) - 2)
        path = _first_path_events(ohlcv, signal_i, deadline_i, int(signal["side"]), support, resistance)
        events.append({**base, **path, "event": path["setup_status"]})
        if path["setup_status"] != "retest_reject":
            continue

        entry_i = int(path["retest_i"]) + 1
        side = int(signal["side"])
        entry = float(ohlcv.iloc[entry_i]["open"])
        stop = _stop_price(cfg.stop, side, support, resistance, path)
        target = _target_price(cfg.target, side, support, resistance)
        order = {
            **base,
            "event": "paper_order",
            "entry_i": entry_i,
            "entry_time": ohlcv.iloc[entry_i]["open_time"],
            "side": side,
            "entry": entry,
            "stop": stop,
            "target": target,
            "risk": abs(entry - stop),
            "target_r": abs(target - entry) / abs(entry - stop) if abs(entry - stop) > 0 else math.nan,
        }
        orders.append(order)
        sim = _simulate_trade(ohlcv, entry_i, side, entry, stop, target, cfg)
        trades.append({**order, **sim})

    return pd.DataFrame(events), pd.DataFrame(orders), pd.DataFrame(trades)


def _base(signal: pd.Series, cfg: FirstFishConfig) -> dict[str, Any]:
    return {
        "strategy": cfg.name,
        "role": cfg.role,
        "mode": cfg.mode,
        "signal_id": signal["signal_id"],
        "signal_idx": int(signal["idx"]),
        "signal_time": signal["time"],
        "side": int(signal["side"]),
        "flow_state": signal.get("flow_state"),
        "delta_zscore_96": signal.get("delta_zscore_96"),
        "regime_4h": signal.get("regime_4h"),
    }


def _flow_gate_ok(row: pd.Series, gate: str) -> bool:
    if gate == "none":
        return True
    side = int(row["side"])
    flow = str(row.get("flow_state", ""))
    delta_z = float(row.get("delta_zscore_96", np.nan))
    if side == 1:
        q1 = flow == "aggressive_buying" and np.isfinite(delta_z) and delta_z >= 0.5
        q2 = flow in {"aggressive_buying", "sell_pressure_easing"}
    else:
        q1 = flow == "aggressive_selling" and np.isfinite(delta_z) and delta_z <= -0.5
        q2 = flow in {"aggressive_selling", "buy_pressure_easing"}
    if gate == "Q1_reverse_only":
        return q1
    if gate == "Q1Q2_reverse":
        return q2
    raise ValueError(f"Unknown flow gate: {gate}")


def _regime_gate_ok(row: pd.Series, gate: str) -> bool:
    regime = str(row.get("regime_4h", ""))
    if gate == "all":
        return True
    if gate == "compression":
        return regime == "compression"
    if gate == "high_vol":
        return regime == "high_vol"
    if gate == "compression_or_high_vol":
        return regime in {"compression", "high_vol"}
    raise ValueError(f"Unknown regime gate: {gate}")


def _first_path_events(ohlcv: pd.DataFrame, signal_i: int, deadline_i: int, side: int, support: float, resistance: float) -> dict[str, Any]:
    out: dict[str, Any] = {
        "setup_status": "no_fakeout",
        "fakeout_i": np.nan,
        "reclaim_i": np.nan,
        "retest_i": np.nan,
        "fakeout_extreme": np.nan,
        "retest_extreme": np.nan,
    }
    deadline_i = min(deadline_i, len(ohlcv) - 1)
    fakeout_i = None
    for i in range(signal_i + 1, deadline_i + 1):
        bar = ohlcv.iloc[i]
        if side == 1 and float(bar["low"]) <= support:
            fakeout_i = i
            break
        if side == -1 and float(bar["high"]) >= resistance:
            fakeout_i = i
            break
    if fakeout_i is None:
        return out

    out["fakeout_i"] = fakeout_i
    out["setup_status"] = "no_reclaim"
    reclaim_i = None
    for i in range(fakeout_i, deadline_i + 1):
        close = float(ohlcv.iloc[i]["close"])
        if side == 1 and close > support:
            reclaim_i = i
            break
        if side == -1 and close < resistance:
            reclaim_i = i
            break
    if reclaim_i is None:
        return out

    out["reclaim_i"] = reclaim_i
    out["setup_status"] = "no_retest_reject"
    retest_i = None
    for i in range(reclaim_i + 1, deadline_i + 1):
        bar = ohlcv.iloc[i]
        if side == 1 and float(bar["low"]) <= support and float(bar["close"]) > support:
            retest_i = i
            break
        if side == -1 and float(bar["high"]) >= resistance and float(bar["close"]) < resistance:
            retest_i = i
            break
    if retest_i is None:
        return out

    path_bars = ohlcv.iloc[fakeout_i:retest_i + 1]
    out["retest_i"] = retest_i
    out["setup_status"] = "retest_reject"
    out["fakeout_extreme"] = float(path_bars["low"].min()) if side == 1 else float(path_bars["high"].max())
    out["retest_extreme"] = float(ohlcv.iloc[retest_i]["low"]) if side == 1 else float(ohlcv.iloc[retest_i]["high"])
    return out


def _target_price(kind: str, side: int, support: float, resistance: float) -> float:
    if kind == "mid_range":
        return (support + resistance) / 2
    if kind == "full_range":
        return resistance if side == 1 else support
    raise ValueError(kind)


def _stop_price(mode: str, side: int, support: float, resistance: float, events: dict[str, Any]) -> float:
    width = resistance - support
    if mode == "edge_0.30":
        return support - 0.30 * width if side == 1 else resistance + 0.30 * width
    if mode == "edge_0.50":
        return support - 0.50 * width if side == 1 else resistance + 0.50 * width
    if mode == "fakeout_extreme_0.05":
        ext = float(events["fakeout_extreme"])
        return ext - 0.05 * width if side == 1 else ext + 0.05 * width
    raise ValueError(mode)


def _simulate_trade(ohlcv: pd.DataFrame, entry_i: int, side: int, entry: float, stop: float, target: float, cfg: FirstFishConfig) -> dict[str, Any]:
    risk = abs(entry - stop)
    if not np.isfinite(risk) or risk <= 0:
        return {"trade_status": "bad_risk"}
    if side == 1 and not (stop < entry < target):
        return {"trade_status": "bad_geometry"}
    if side == -1 and not (target < entry < stop):
        return {"trade_status": "bad_geometry"}

    end_i = min(entry_i + cfg.max_trade_bars, len(ohlcv) - 1)
    for offset, (_, bar) in enumerate(ohlcv.iloc[entry_i:end_i + 1].iterrows()):
        high, low = float(bar["high"]), float(bar["low"])
        target_hit = high >= target if side == 1 else low <= target
        stop_hit = low <= stop if side == 1 else high >= stop
        if target_hit and stop_hit:
            raw_r = -1.0
            exit_px = stop
            return _trade_result("stop_first", True, entry_i + offset, ohlcv, exit_px, raw_r, entry, risk, cfg)
        if stop_hit:
            raw_r = -1.0
            exit_px = stop
            return _trade_result("stop_first", False, entry_i + offset, ohlcv, exit_px, raw_r, entry, risk, cfg)
        if target_hit:
            raw_r = abs(target - entry) / risk
            exit_px = target
            return _trade_result("target_first", False, entry_i + offset, ohlcv, exit_px, raw_r, entry, risk, cfg)

    exit_px = float(ohlcv.iloc[end_i]["close"])
    raw_r = (exit_px - entry) / risk if side == 1 else (entry - exit_px) / risk
    return _trade_result("time_exit", False, end_i, ohlcv, exit_px, raw_r, entry, risk, cfg)


def _trade_result(outcome: str, conflict: bool, exit_i: int, ohlcv: pd.DataFrame, exit_px: float, raw_r: float, entry: float, risk: float, cfg: FirstFishConfig) -> dict[str, Any]:
    cost_r = ((abs(entry) + abs(exit_px)) * cfg.one_way_cost) / risk
    return {
        "trade_status": "trade",
        "outcome": outcome,
        "same_bar_conflict": conflict,
        "exit_i": exit_i,
        "exit_time": ohlcv.iloc[exit_i]["open_time"],
        "exit_price": exit_px,
        "raw_r": raw_r,
        "adj_r": raw_r - cost_r,
        "cost_r": cost_r,
    }
