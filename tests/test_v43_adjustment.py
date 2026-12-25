import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from trading_bot.config import Settings
from trading_bot.engine_v43 import TradingEngineV43
from trading_bot.scoring import Score
from trading_bot.state import StateStore


def _engine(tmp_path, frames):
    engine = TradingEngineV43.__new__(TradingEngineV43)
    engine.settings = Settings(
        state_path=tmp_path / "state.json",
        journal_path=tmp_path / "trades.csv",
    )
    engine.timezone = ZoneInfo("Europe/Paris")
    engine.store = StateStore(engine.settings.state_path, engine.settings.journal_path)
    engine.state = {}
    engine.market_data = SimpleNamespace(download_universe=lambda *args, **kw: frames)
    return engine


def test_delayed_structure_cannot_enter(tmp_path):
    engine = _engine(tmp_path, {})
    score = SimpleNamespace(eligible=True, ticker="TEST.PA")
    engine._selection_current = {
        "TEST.PA": {"confirmed": True, "entry_fresh": False}
    }
    assert not engine._entry_confirmed(score)
    # No market query or opening is attempted even when confirmed is stale.
    engine.market_data = None
    engine._open_position(datetime.now(engine.timezone), score)
    assert "position" not in engine.state


def test_minute_confirmation_allows_fresh_structure(tmp_path):
    now = datetime(2026, 12, 9, 10, 20, tzinfo=ZoneInfo("Europe/Paris"))
    index = pd.date_range(end=now - timedelta(minutes=1), periods=16, freq="min")
    closes = [100.08 + 0.012 * i for i in range(15)] + [100.35]
    bars = pd.DataFrame(
        {
            "Open": closes, "High": [x + 0.04 for x in closes],
            "Low": [x - 0.04 for x in closes], "Close": closes,
            "Volume": [100] * 15 + [200],
        }, index=index,
    )
    benchmark = bars.copy()
    benchmark[["Open", "High", "Low", "Close"]] = 100.0
    engine = _engine(tmp_path, {"TEST.PA": bars, "^FCHI": benchmark})
    score = Score(
        ticker="TEST.PA", name="Test", sector="Test", final=74,
        quantitative=75, market=50, sector_score=50, news=50,
        level="SIGNAL", eligible=True, reasons=(),
        snapshot={"timestamp": (now - timedelta(minutes=21)).isoformat(),
                  "ema20": 99.9, "return_open_pct": 0.5},
    )
    engine._rank_for_entry([score], now, 0)
    assert engine._entry_confirmed(score)
    assert engine._selection_current["TEST.PA"]["confirmation_mode"] == "MINUTE"
    engine._rank_for_entry([score], now + timedelta(minutes=16), 0)
    assert not engine._entry_confirmed(score)


def test_labels_wait_and_retry_without_inventing_bars(tmp_path):
    tz = ZoneInfo("Europe/Paris")
    before = datetime(2026, 12, 9, 17, 30, tzinfo=tz)
    ready = before + timedelta(minutes=15)
    index = pd.date_range(
        start=before.replace(hour=17, minute=17), periods=3, freq="min"
    )
    bars = pd.DataFrame(
        {"Open": 100.0, "High": 100.1, "Low": 99.9, "Close": 100.0,
         "Volume": 100}, index=index,
    )
    frames = {"TEST.PA": bars.iloc[:-1]}
    engine = _engine(tmp_path, frames)
    observed = before.replace(hour=17, minute=16, second=5)
    source = tmp_path / "selection_v43.jsonl"
    source.write_text(json.dumps({
        "scan": observed.isoformat(), "ticker": "TEST.PA",
        "observed_at": observed.isoformat(), "context": {"atr_pct": 0.5},
    }) + "\n")
    target = tmp_path / "selection_labels_20261209.jsonl"
    engine._finalize_selection_labels(before)
    assert not target.exists()
    engine._finalize_selection_labels(ready)
    assert json.loads(target.read_text())["label"]["outcome"] == "NO_DATA"
    frames["TEST.PA"] = bars.iloc[[-1]]
    engine._finalize_selection_labels(ready + timedelta(minutes=5))
    assert json.loads(target.read_text())["label"]["outcome"] == "NO_DATA"
    engine._finalize_selection_labels(ready + timedelta(minutes=10))
    assert json.loads(target.read_text())["label"]["outcome"] == "TIME_EXIT"
    raw = pd.read_csv(tmp_path / "selection_bars_20261209.csv")
    assert len(raw) == 3
