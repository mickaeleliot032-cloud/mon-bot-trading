from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from trading_bot.selection import completed_minutes, evaluate_setup, label_trade


def _fixture():
    now = datetime(2026, 12, 8, 9, 20, tzinfo=ZoneInfo("Europe/Paris"))
    index = pd.date_range(end=now - timedelta(minutes=1), periods=16, freq="min")
    closes = [100.08 + 0.012 * i for i in range(15)] + [100.35]
    bars = pd.DataFrame(
        {
            "Open": closes,
            "High": [x + 0.04 for x in closes],
            "Low": [x - 0.04 for x in closes],
            "Close": closes,
            "Volume": [100] * 15 + [200],
        },
        index=index,
    )
    market = bars.copy()
    market[["Open", "High", "Low", "Close"]] = 100.0
    snapshot = {
        "timestamp": (now - timedelta(minutes=5)).isoformat(),
        "ema20": 99.9,
        "return_open_pct": 0.5,
    }
    return now, bars, market, snapshot


def test_breakout_is_detected_after_consolidation():
    now, bars, market, snapshot = _fixture()
    result = evaluate_setup(bars, market, snapshot, now)
    assert result["setup"] == "CONSOLIDATION"
    assert result["watch"]
    assert result["relative_5m"] > 0


def test_future_bars_cannot_change_selection():
    now, bars, market, snapshot = _fixture()
    future = bars.iloc[[-1]].copy()
    future.index = pd.DatetimeIndex([now])
    future[["Open", "High", "Low", "Close"]] = 500.0
    assert len(completed_minutes(pd.concat([bars, future]), now)) == len(bars)
    assert evaluate_setup(pd.concat([bars, future]), market, snapshot, now) == (
        evaluate_setup(bars, market, snapshot, now)
    )


def test_stale_data_refused():
    now, bars, market, snapshot = _fixture()
    result = evaluate_setup(bars, market, snapshot, now + timedelta(minutes=4))
    assert result["setup"] == "NONE"
    assert result["reason"] == "DONNEES_RETARDEES"


def test_extension_without_new_reprise_refused():
    now, bars, market, snapshot = _fixture()
    bars.iloc[-1, bars.columns.get_loc("Close")] = 103.0
    bars.iloc[-1, bars.columns.get_loc("High")] = 103.1
    assert evaluate_setup(bars, market, snapshot, now)["setup"] == "NONE"


def test_first_barrier_stop_first_when_ambiguous():
    now, bars, _, _ = _fixture()
    start = now - timedelta(minutes=3)
    path = bars.loc[bars.index >= start].copy()
    path.loc[start, ["Open", "High", "Low", "Close"]] = [100, 102, 99, 101]
    result = label_trade(path, start, now, 1.0, 0.6)
    assert result["outcome"] == "SL_FIRST"
    assert abs(result["gross_return_pct"] + 0.6) < 1e-8


def test_first_barrier_does_not_use_predecision_bar():
    now, bars, _, _ = _fixture()
    start = now - timedelta(minutes=2)
    bars.loc[start - timedelta(minutes=1), "High"] = 200
    bars.loc[start, ["Open", "High", "Low", "Close"]] = [100, 101.1, 99.9, 101]
    result = label_trade(bars, start, now, 1.0, 0.6)
    assert result["outcome"] == "TP_FIRST"
    assert result["entry_time"] == start.isoformat()
