from __future__ import annotations

import numpy as np
import pandas as pd


MA_LEN = 20
ATR_LEN = 14
VOL_LEN = 20
TREND_MA_SLOPE_MIN = 0.02
COMPRESSION_ATR_PCTILE = 0.20
HIGH_VOL_ATR_PCTILE = 0.80


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = ATR_LEN) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    return ema(tr, period)


def pivot_highs(high: pd.Series, n: int = 3) -> pd.Series:
    result = pd.Series(np.nan, index=high.index)
    values = high.to_numpy()
    for i in range(n, len(values) - n):
        if values[i] > values[i - n:i].max() and values[i] > values[i + 1:i + n + 1].max():
            result.iloc[i + n] = values[i]
    return result


def pivot_lows(low: pd.Series, n: int = 3) -> pd.Series:
    result = pd.Series(np.nan, index=low.index)
    values = low.to_numpy()
    for i in range(n, len(values) - n):
        if values[i] < values[i - n:i].min() and values[i] < values[i + 1:i + n + 1].min():
            result.iloc[i + n] = values[i]
    return result


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    out["ma20"] = close.rolling(MA_LEN, min_periods=MA_LEN).mean()
    out["ma50"] = close.rolling(50, min_periods=50).mean()
    out["ma20_slope"] = (out["ma20"] - out["ma20"].shift(4)) / out["ma20"].shift(4) * 100
    out["atr"] = atr(out)
    out["avg_vol"] = out["volume"].rolling(VOL_LEN, min_periods=VOL_LEN).mean()
    out["volume_ratio"] = out["volume"] / out["avg_vol"].replace(0, np.nan)

    out["atr_percentile"] = out["atr"].rolling(14 * 96, min_periods=14 * 96).rank(pct=True)
    out["volatility_state"] = "normal"
    out.loc[out["atr_percentile"] <= COMPRESSION_ATR_PCTILE, "volatility_state"] = "compression"
    out.loc[out["atr_percentile"] >= HIGH_VOL_ATR_PCTILE, "volatility_state"] = "high_vol"

    high_vol = out["volatility_state"].eq("high_vol")
    compression = out["volatility_state"].eq("compression")
    trend_up = (out["close"] > out["ma20"]) & (out["ma20"] > out["ma50"]) & (out["ma20_slope"] > TREND_MA_SLOPE_MIN)
    trend_down = (out["close"] < out["ma20"]) & (out["ma20"] < out["ma50"]) & (out["ma20_slope"] < -TREND_MA_SLOPE_MIN)
    out["regime"] = "range"
    out.loc[trend_up & ~high_vol, "regime"] = "trend_up"
    out.loc[trend_down & ~high_vol, "regime"] = "trend_down"
    out.loc[compression & ~high_vol, "regime"] = "compression"
    out.loc[high_vol, "regime"] = "high_vol"

    body = (out["close"] - out["open"]).abs()
    out["candle_body_pct"] = body / out["open"] * 100
    out["upper_wick_pct"] = (out["high"] - np.maximum(out["open"], out["close"])) / out["open"] * 100
    out["lower_wick_pct"] = (np.minimum(out["open"], out["close"]) - out["low"]) / out["open"] * 100
    return out


def add_4h_structure(df_15m: pd.DataFrame, df_4h: pd.DataFrame) -> pd.DataFrame:
    ctx = add_basic_features(df_4h.copy())
    ctx["resistance_4h"] = pivot_highs(ctx["high"], n=3).ffill(limit=1000)
    ctx["support_4h"] = pivot_lows(ctx["low"], n=3).ffill(limit=1000)
    ctx = ctx.rename(
        columns={
            "regime": "regime_4h",
            "volatility_state": "volatility_state_4h",
            "atr_percentile": "atr_percentile_4h",
        }
    )
    keep = ["open_time", "support_4h", "resistance_4h", "regime_4h", "volatility_state_4h", "atr_percentile_4h"]
    ctx = ctx[keep].sort_values("open_time")
    return pd.merge_asof(df_15m.sort_values("open_time"), ctx, on="open_time", direction="backward")


def add_flow_features(df: pd.DataFrame, taker_flow: pd.DataFrame) -> pd.DataFrame:
    tf = taker_flow.copy()
    tf["delta_base"] = tf["taker_buy_base_volume"] - tf["taker_sell_base_volume"]
    tf["delta_quote"] = tf["taker_buy_quote_volume"] - tf["taker_sell_quote_volume"]
    denom = tf["taker_buy_quote_volume"] + tf["taker_sell_quote_volume"]
    tf["imbalance_quote"] = np.where(denom > 0, tf["delta_quote"] / denom, 0)
    tf["cvd_quote_cum"] = tf["delta_quote"].cumsum()
    tf["cvd_slope_12"] = tf["cvd_quote_cum"] - tf["cvd_quote_cum"].shift(12)
    delta_roll = tf["delta_quote"].rolling(96, min_periods=48)
    tf["delta_zscore_96"] = (tf["delta_quote"] - delta_roll.mean()) / delta_roll.std().replace(0, np.nan)
    imb_roll = tf["imbalance_quote"].rolling(96, min_periods=48)
    tf["imbalance_zscore_96"] = (tf["imbalance_quote"] - imb_roll.mean()) / imb_roll.std().replace(0, np.nan)
    tf["flow_state"] = "flow_neutral"
    tf.loc[(tf["delta_zscore_96"] > 1.5) & (tf["cvd_slope_12"] > 0), "flow_state"] = "aggressive_buying"
    tf.loc[(tf["delta_zscore_96"] < -1.5) & (tf["cvd_slope_12"] < 0), "flow_state"] = "aggressive_selling"
    tf.loc[(tf["delta_zscore_96"] > 1.0) & (tf["cvd_slope_12"] < 0), "flow_state"] = "sell_pressure_easing"
    tf.loc[(tf["delta_zscore_96"] < -1.0) & (tf["cvd_slope_12"] > 0), "flow_state"] = "buy_pressure_easing"
    keep = ["open_time", "delta_zscore_96", "imbalance_zscore_96", "flow_state"]
    return pd.merge_asof(df.sort_values("open_time"), tf[keep].sort_values("open_time"), on="open_time", direction="backward")


def build_feature_table(ohlcv_15m: pd.DataFrame, ohlcv_4h: pd.DataFrame, taker_flow: pd.DataFrame) -> pd.DataFrame:
    df = add_basic_features(ohlcv_15m)
    df = add_4h_structure(df, ohlcv_4h)
    df = add_flow_features(df, taker_flow)
    return df.reset_index(drop=True)
