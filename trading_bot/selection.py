"""Selection experimentale V4.3: configurations causales sur barres cloturees."""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any

import pandas as pd

# Freshness of a completed bar, not its opening timestamp.
MAX_CONTEXT_AGE_SECONDS = 25 * 60
MAX_OBSERVATION_AGE_SECONDS = 25 * 60
MAX_ENTRY_AGE_SECONDS = 180


def completed_minutes(
    frame: pd.DataFrame | None, now: datetime
) -> pd.DataFrame:
    """Ne conserve que les bougies 1m deja terminees de la seance."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    bars = frame[required].apply(pd.to_numeric, errors="coerce").dropna()
    bars.index = pd.to_datetime(bars.index, utc=True).tz_convert(now.tzinfo)
    bars = bars.sort_index()
    bars = bars.loc[~bars.index.duplicated(keep="last")]
    end = bars.index + pd.Timedelta(minutes=1)
    return bars.loc[
        (bars.index.date == now.date())
        & (bars.index.hour * 60 + bars.index.minute >= 540)
        & (bars.index.hour * 60 + bars.index.minute < 1050)
        & (end <= now)
    ]


def evaluate_setup(
    frame: pd.DataFrame | None,
    benchmark: pd.DataFrame | None,
    snapshot: dict[str, Any],
    now: datetime,
    *,
    min_volume_ratio: float = 1.1,
    max_vwap_distance: float = 1.0,
    max_consolidation: float = 0.65,
    max_extension: float = 0.25,
) -> dict[str, Any]:
    """Score de structure (non probabiliste), jamais une prevision de gain."""
    bars = completed_minutes(frame, now)
    market = completed_minutes(benchmark, now)
    result: dict[str, Any] = {
        "setup": "NONE", "watch": False, "quality": 0.0,
        "reason": "DONNEES_INSUFFISANTES", "entry_fresh": False,
        "minute_confirmed": False,
    }
    # Document delays even if the series is unusable.
    if not bars.empty:
        result["price_age_seconds"] = round(
            (now - bars.index[-1] - pd.Timedelta(minutes=1)).total_seconds(), 2
        )
    if not market.empty:
        result["benchmark_age_seconds"] = round(
            (now - market.index[-1] - pd.Timedelta(minutes=1)).total_seconds(), 2
        )
    context_close = pd.Timestamp(snapshot["timestamp"]) + pd.Timedelta(minutes=5)
    context_age = (now - context_close).total_seconds()
    result["context_age_seconds"] = round(context_age, 2)
    if len(bars) < 16 or len(market) < 6:
        return result
    if not 0 <= context_age <= MAX_CONTEXT_AGE_SECONDS:
        return {**result, "reason": "CONTEXTE_RETARDE"}
    # Align the minute observations with the index. Never use a future bar
    # or substitute an unaligned benchmark.
    common_index = bars.index.intersection(market.index)
    if common_index.empty:
        return {**result, "reason": "BENCHMARK_INCOMPLET"}
    stamp = common_index[-1]
    bars = bars.loc[:stamp]
    market = market.loc[:stamp]
    age = (now - stamp - pd.Timedelta(minutes=1)).total_seconds()
    result["aligned_age_seconds"] = round(age, 2)
    if age > MAX_OBSERVATION_AGE_SECONDS:
        return {**result, "reason": "DONNEES_RETARDEES"}
    if len(bars) < 16 or len(market) < 6:
        return result
    # A context may be delayed but it must not be newer than the aligned
    # minute series when evaluating a historical structure.
    if context_close > stamp + pd.Timedelta(minutes=1):
        return {**result, "reason": "CONTEXTE_NON_ALIGNE"}
    recent = bars.tail(16)
    if not (
        recent.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=1)
    ).all():
        return {**result, "reason": "BOUGIES_MANQUANTES"}
    reference = stamp - pd.Timedelta(minutes=5)
    if reference not in market.index:
        return {**result, "reason": "BENCHMARK_INCOMPLET"}
    close = bars["Close"]
    price = float(close.iloc[-1])
    if not isfinite(price) or price <= 0 or float(bars["Volume"].sum()) <= 0:
        return result
    if (recent[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return result
    if (recent["Volume"] < 0).any():
        return result
    volume = bars["Volume"]
    typical = (bars["High"] + bars["Low"] + close) / 3
    vwap = float((typical * volume).sum() / volume.sum())
    if not isfinite(vwap) or vwap <= 0:
        return result
    dist = (price / vwap - 1) * 100
    mom1 = (price / float(close.iloc[-2]) - 1) * 100
    mom5 = (price / float(close.iloc[-6]) - 1) * 100
    prev5 = (float(close.iloc[-6]) / float(close.iloc[-11]) - 1) * 100
    market_now = float(market.loc[stamp, "Close"])
    market_before = float(market.loc[reference, "Close"])
    if not (isfinite(market_now) and isfinite(market_before)):
        return result
    if market_now <= 0 or market_before <= 0:
        return result
    relative5 = mom5 - (market_now / market_before - 1) * 100
    base = bars.iloc[-11:-1]
    resistance = float(base["High"].max())
    support = float(base["Low"].min())
    width = (resistance / support - 1) * 100
    baseline = float(base["Volume"].median())
    vol = float(volume.iloc[-1]) / baseline if baseline > 0 else 0.0
    local_high = float(bars.iloc[-16:-1]["High"].max())
    pullback = (local_high / support - 1) * 100
    extension = (price / resistance - 1) * 100
    # Parametres initiaux: hypothese a valider, pas de fit sur les 18 trades.
    watch = (
        price > vwap and price > float(snapshot["ema20"])
        and float(snapshot["return_open_pct"]) > 0 and dist <= max_vwap_distance
    )
    common = (
        watch and mom1 > 0 and mom5 > 0 and relative5 > 0
        and vol >= min_volume_ratio
    )
    breakout = (
        common and 0.10 <= width <= max_consolidation
        and 0 <= extension <= max_extension
    )
    rebound = (
        common and 0.20 <= pullback <= 0.85
        and support <= vwap * 1.003
        and price > float(bars.iloc[-4:-1]["High"].max())
        and mom5 > prev5 and dist <= 0.6
    )
    setup = "CONSOLIDATION" if breakout else "REBOND" if rebound else "NONE"
    quality = (
        25 * min(max(relative5, 0) / 0.4, 1)
        + 25 * min(max(mom5 - prev5, 0) / 0.4, 1)
        + 20 * min(vol / 2.5, 1)
        + 20 * max(0, 1 - abs(dist - 0.35) / 0.65)
        + 10 * min(max(mom1, 0) / 0.2, 1)
    )
    # Two consecutive rising, completed closes above trend and VWAP.
    # This can confirm a setup without waiting another five-minute scan.
    prior_volume = float(volume.iloc[:-1].sum())
    prior_vwap = (
        float((typical.iloc[:-1] * volume.iloc[:-1]).sum()) / prior_volume
        if prior_volume > 0 else float("inf")
    )
    prior_close = float(close.iloc[-2])
    minute_confirmed = (
        setup != "NONE" and prior_close > float(close.iloc[-3])
        and prior_close > prior_vwap and prior_close > float(snapshot["ema20"])
    )
    entry_fresh = 0 <= age <= MAX_ENTRY_AGE_SECONDS
    return {
        **result,
        "setup": setup, "watch": bool(watch), "quality": round(quality, 2),
        "reason": "CONFIGURATION" if setup != "NONE" else "PAS_DE_REPRISE",
        "entry_fresh": entry_fresh,
        "minute_confirmed": bool(minute_confirmed),
        "extension_pct": extension,
        "price": price, "timestamp": stamp.isoformat(),
        "momentum_1m": mom1, "momentum_5m": mom5,
        "acceleration": mom5 - prev5, "relative_5m": relative5,
        "vwap_distance_pct": dist, "consolidation_pct": width,
        "volume_ratio_1m": vol, "pullback_pct": pullback,
    }


def label_trade(
    bars: pd.DataFrame,
    observed: datetime,
    deadline: datetime,
    tp_pct: float,
    sl_pct: float,
) -> dict[str, Any]:
    """Label causal a trois barrieres fixes, pas le P&L reel du moteur."""
    start = pd.Timestamp(observed).ceil("min")
    cutoff = pd.Timestamp(deadline)
    if bars.empty or start >= cutoff:
        return {"outcome": "NO_DATA", "missing_reason": "NO_SESSION_OR_AFTER_DEADLINE"}
    path = bars.loc[(bars.index >= start) & (bars.index < cutoff)]
    if path.empty or path.index[0] != start:
        return {"outcome": "NO_DATA", "missing_reason": "MISSING_ENTRY_BAR"}
    entry = float(path["Open"].iloc[0])
    if not isfinite(entry) or entry <= 0 or min(tp_pct, sl_pct) <= 0:
        return {"outcome": "NO_DATA", "missing_reason": "INVALID_ENTRY"}
    tp = entry * (1 + tp_pct / 100)
    sl = entry * (1 - sl_pct / 100)
    expected = start
    for stamp, bar in path.iterrows():
        if stamp != expected:
            return {"outcome": "NO_DATA", "missing_reason": "GAP_BEFORE_BARRIER"}
        opening, high, low = (float(bar[k]) for k in ("Open", "High", "Low"))
        # En cas de saut de prix, ne suppose pas une execution au stop.
        if opening <= sl:
            outcome, exit_price = "SL_FIRST", opening
        elif opening >= tp:
            outcome, exit_price = "TP_FIRST", tp
        elif low <= sl:
            # Convention prudente lorsque TP et SL sont touches ensemble.
            outcome, exit_price = "SL_FIRST", sl
        elif high >= tp:
            outcome, exit_price = "TP_FIRST", tp
        else:
            expected += pd.Timedelta(minutes=1)
            continue
        return {
            "outcome": outcome, "entry_price": entry,
            "exit_price": exit_price, "entry_time": start.isoformat(),
            "exit_bar": stamp.isoformat(),
            "gross_return_pct": (exit_price / entry - 1) * 100,
        }
    if expected != cutoff:
        return {"outcome": "NO_DATA", "missing_reason": "INCOMPLETE_HORIZON"}
    exit_price = float(path["Close"].iloc[-1])
    return {
        "outcome": "TIME_EXIT", "entry_price": entry,
        "exit_price": exit_price, "entry_time": start.isoformat(),
        "exit_bar": path.index[-1].isoformat(),
        "gross_return_pct": (exit_price / entry - 1) * 100,
    }
