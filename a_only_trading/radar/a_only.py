from __future__ import annotations

import numpy as np
import pandas as pd


def detect_a_only(features: pd.DataFrame, profile: dict) -> pd.DataFrame:
    df = features.copy()
    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
    sup, res = df["support_4h"], df["resistance_4h"]

    zone_pct = float(profile["zone_pct"])
    reversal_pct = float(profile["reversal_pct"])
    vol_mult = float(profile["vol_mult"])

    near_support = sup.notna() & ((c - sup).abs() / c * 100 <= zone_pct)
    near_resistance = res.notna() & ((c - res).abs() / c * 100 <= zone_pct) & ~near_support
    ma_over = (c > df["ma20"]) & (c.shift() <= df["ma20"].shift())
    ma_under = (c < df["ma20"]) & (c.shift() >= df["ma20"].shift())
    reclaim_long = ma_over | ((c > df["ma20"]) & (c > o))
    reclaim_short = ma_under | ((c < df["ma20"]) & (c < o))
    ret = (c - c.shift()) / c.shift() * 100
    if "avg_vol" in df.columns:
        volume_ok = v > df["avg_vol"] * vol_mult
    else:
        volume_ok = df["volume_ratio"] > vol_mult

    if "signal" not in df.columns:
        long_raw = near_support & reclaim_long & (ret >= reversal_pct) & volume_ok
        short_raw = near_resistance & reclaim_short & ((-ret) >= reversal_pct) & volume_ok
        df["signal"] = np.where(long_raw, 1, np.where(short_raw, -1, 0))
    if "candle_body_pct" not in df.columns:
        df["candle_body_pct"] = (c - o).abs() / o * 100
    if "upper_wick_pct" not in df.columns:
        df["upper_wick_pct"] = (h - np.maximum(o, c)) / o * 100
    if "lower_wick_pct" not in df.columns:
        df["lower_wick_pct"] = (np.minimum(o, c) - l) / o * 100

    df["reclaim_type"] = "none"
    df.loc[ma_over, "reclaim_type"] = "crossover"
    df.loc[ma_under, "reclaim_type"] = "crossunder"
    df.loc[(c > df["ma20"]) & (o > df["ma20"]) & ~ma_over, "reclaim_type"] = "close_above_ma"
    df.loc[(c < df["ma20"]) & (o < df["ma20"]) & ~ma_under, "reclaim_type"] = "close_below_ma"
    width = res - sup
    df["pos_in_structure"] = np.where(width > 0, (c - sup) / width, np.nan)

    if "is_a" in df.columns and "is_aplus" in df.columns:
        signal_mask = df["is_a"].astype(bool) & ~df["is_aplus"].astype(bool) & df["signal"].ne(0)
    else:
        signal_mask = df["signal"].ne(0)

    all_signal_idx = df.index[df["signal"].ne(0)].to_numpy()
    rows = []
    for i, row in df[signal_mask].iterrows():
        side = int(row["signal"])
        if _is_a_plus(row, side, profile):
            continue
        rows.append(
            {
                "idx": int(i),
                "signal_id": f"{row['open_time'].isoformat()}:{side}",
                "symbol": row.get("symbol", "BTC/USDT"),
                "time": row["open_time"],
                "side": side,
                "signal_group": "A-only",
                "close": float(row["close"]),
                "support_4h": float(row["support_4h"]),
                "resistance_4h": float(row["resistance_4h"]),
                "flow_state": row.get("flow_state"),
                "delta_zscore_96": float(row.get("delta_zscore_96", np.nan)),
                "regime_4h": row.get("regime_4h"),
                "volatility_state_4h": row.get("volatility_state_4h"),
            }
        )
    signals = pd.DataFrame(rows)
    if signals.empty:
        return signals
    signals = _dedup_signals(signals, float(profile.get("dedup_window_h", 0)))
    next_map = {}
    for idx in signals["idx"].to_numpy():
        pos = np.searchsorted(all_signal_idx, idx, side="right")
        next_map[int(idx)] = int(all_signal_idx[pos]) if pos < len(all_signal_idx) else len(df) - 1
    signals["next_signal_idx"] = signals["idx"].map(next_map).astype(int)
    return signals.reset_index(drop=True)


def _dedup_signals(signals: pd.DataFrame, window_h: float) -> pd.DataFrame:
    if signals.empty or window_h <= 0:
        return signals
    out = signals.sort_values("time").copy()
    keep = []
    last_time = None
    for _, row in out.iterrows():
        t = row["time"]
        if last_time is not None and (t - last_time).total_seconds() / 3600 < window_h:
            keep.append(False)
            continue
        keep.append(True)
        last_time = t
    return out[pd.Series(keep, index=out.index)].reset_index(drop=True)


def _is_a_plus(row: pd.Series, side: int, profile: dict) -> bool:
    pos = float(row.get("pos_in_structure", np.nan))
    if not np.isfinite(pos):
        return False
    pos_thresh = float(profile["pos_thresh"])
    extreme = pos <= pos_thresh if side == 1 else pos >= 1.0 - pos_thresh
    if not extreme:
        return False

    body_pct = max(float(row.get("candle_body_pct", 0.0)), 1e-12)
    wick_body_thresh = float(profile["wick_body_thresh"])
    if side == 1:
        wick_ok = float(row.get("lower_wick_pct", 0.0)) / body_pct > wick_body_thresh
        cross_ok = row.get("reclaim_type") == "crossover"
    else:
        wick_ok = float(row.get("upper_wick_pct", 0.0)) / body_pct > wick_body_thresh
        cross_ok = row.get("reclaim_type") == "crossunder"
    vol_ok = float(row.get("volume_ratio", 0.0)) > float(profile["vol_ratio_thresh"])
    return bool(wick_ok or cross_ok or vol_ok)
