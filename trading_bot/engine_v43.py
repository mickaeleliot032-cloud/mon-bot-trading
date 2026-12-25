"""Moteur V4.3 : prix d'entrée paper basé sur la cotation 1 minute."""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta
from math import isfinite
from typing import Any

import pandas as pd

from trading_bot.engine import TradingEngine
from trading_bot.engine_v42 import TradingEngineV42
from trading_bot.indicators import build_snapshot
from trading_bot.ml_shadow import MLShadowScorer
from trading_bot.scoring import Score
from trading_bot.selection import (
    MAX_ENTRY_AGE_SECONDS,
    completed_minutes,
    evaluate_setup,
    label_trade,
)
from trading_bot.universe import CAC40

LOGGER = logging.getLogger(__name__)


class TradingEngineV43(TradingEngineV42):
    """Selection sur reprises confirmees; ancien score conserve pour analyse."""

    def _rank_for_entry(
        self, ranking: list[Score], now: datetime, market_return: float
    ) -> list[Score]:
        """Une seule decision paper, fondee sur une reprise et sa confirmation."""
        previous = self.state.get("selection_watch", {})
        current: dict[str, Any] = {}
        self._selection_current: dict[str, dict[str, Any]] = {}
        try:
            frames = self.market_data.download_universe(
                [self.settings.benchmark, *(item.ticker for item in ranking)],
                period="1d",
                interval="1m",
            )
        except Exception:
            LOGGER.exception("Collecte minute indisponible : aucune entree.")
            frames = {}
        self._selection_frames = frames
        benchmark = frames.get(self.settings.benchmark)
        for item in ranking:
            context = item.snapshot
            try:
                # The 5m snapshot and the 1m feed may arrive at different
                # times. Rebuild the trend context at the aligned minute
                # rather than comparing prices from different market times.
                minute = completed_minutes(frames.get(item.ticker), now)
                market_minutes = completed_minutes(benchmark, now)
                shared = minute.index.intersection(market_minutes.index)
                if not shared.empty:
                    aligned_close = shared[-1] + pd.Timedelta(minutes=1)
                    context_close = pd.Timestamp(context["timestamp"]) + pd.Timedelta(
                        minutes=5
                    )
                    if context_close > aligned_close:
                        context_frame = getattr(
                            self, "_selection_context_frames", {}
                        ).get(item.ticker)
                        if context_frame is not None:
                            aligned = build_snapshot(
                                context_frame, aligned_close.to_pydatetime(),
                                self.settings.timezone, completed_only=True,
                            )
                            if aligned is not None:
                                context = aligned
                result = evaluate_setup(
                    frames.get(item.ticker), benchmark, context, now
                )
                result["selection_context_timestamp"] = context["timestamp"]
            except Exception:
                LOGGER.exception("Configuration invalide : %s", item.ticker)
                result = {"setup": "NONE", "watch": False, "quality": 0.0,
                          "reason": "ERREUR_DONNEES"}
            prior = previous.get(item.ticker, {})
            confirmed = False
            if result.get("watch") and item.eligible:
                stamp = result.get("timestamp")
                if stamp and prior.get("timestamp") and prior.get("scan"):
                    try:
                        elapsed = (
                            now - datetime.fromisoformat(prior["scan"])
                        ).total_seconds()
                        confirmed = (
                            0 < elapsed <= 900
                            and stamp > prior["timestamp"]
                            and result["setup"] != "NONE"
                        )
                    except (TypeError, ValueError):
                        pass
                current[item.ticker] = {"timestamp": stamp, "scan": now.isoformat()}
            prior_confirmed = confirmed
            structurally_confirmed = (
                result.get("setup") != "NONE"
                and (prior_confirmed or result.get("minute_confirmed", False))
            )
            confirmed = bool(
                item.eligible and structurally_confirmed and result.get("entry_fresh")
            )
            result["structure_confirmed"] = bool(structurally_confirmed)
            result["confirmation_mode"] = (
                "MINUTE" if result.get("minute_confirmed") else
                "SCAN_PRECEDENT" if prior_confirmed else "NONE"
            )
            result["confirmed"] = confirmed
            # Each exploratory threshold is evaluated independently, logged
            # only, and never changes the active entry decision.
            variants = (
                ("volume_1_0", "volume_ratio_1m", 1.0, 1.1, True,
                 {"min_volume_ratio": 1.0}),
                ("vwap_1_2", "vwap_distance_pct", 1.0, 1.2, False,
                 {"max_vwap_distance": 1.2}),
                ("consolidation_0_85", "consolidation_pct", 0.65, 0.85, False,
                 {"max_consolidation": 0.85}),
                ("extension_0_35", "extension_pct", 0.25, 0.35, False,
                 {"max_extension": 0.35}),
            )
            for name, feature, low, high, lower_bound, kwargs in variants:
                variant_setup = result["setup"]
                value = result.get(feature)
                in_band = value is not None and (
                    low <= value < high if lower_bound else low < value <= high
                )
                if variant_setup == "NONE" and in_band:
                    try:
                        variant_setup = evaluate_setup(
                            frames.get(item.ticker), benchmark, context, now, **kwargs
                        )["setup"]
                    except Exception:
                        LOGGER.exception("Simulation seuil %s indisponible", name)
                result[f"test_{name}_setup"] = variant_setup
            result["eligible"] = bool(item.eligible)
            if not item.eligible:
                result["reason"] = "GAP_NON_ELIGIBLE"
            elif result.get("aligned_age_seconds", 0) > MAX_ENTRY_AGE_SECONDS:
                result["structure_reason"] = result["reason"]
                result["reason"] = "PRIX_1M_RETARDE"
            elif result["setup"] != "NONE" and not confirmed:
                result["reason"] = "ATTENTE_CONFIRMATION"
            self._selection_current[item.ticker] = result
        self.state["selection_watch"] = current
        ranking.sort(
            key=lambda item: (
                self._selection_current[item.ticker]["confirmed"],
                item.eligible,
                self._selection_current[item.ticker]["watch"],
                self._selection_current[item.ticker]["quality"],
                item.final,
            ),
            reverse=True,
        )
        # Conservation de toutes les observations, y compris les rejets.
        try:
            path = self.settings.state_path.parent / "selection_v43.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            observed_at = datetime.now(self.timezone).isoformat()
            with path.open("a", encoding="utf-8") as handle:
                for rank, item in enumerate(ranking, start=1):
                    row = {
                        "scan": now.isoformat(), "ticker": item.ticker,
                        "observed_at": observed_at,
                        "rank": rank, "legacy_score": item.final,
                        "market_return": market_return,
                        "context": item.snapshot,
                        "sector": item.sector,
                        **self._selection_current[item.ticker],
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            LOGGER.exception("Journal de selection indisponible.")
        reasons = Counter(r["reason"] for r in self._selection_current.values())
        LOGGER.info(
            "Selection V4.3 : %d structures, %d confirmees, %d prix frais sur %d "
            "actions. Motifs : %s",
            sum(r.get("setup") != "NONE" for r in self._selection_current.values()),
            sum(r["confirmed"] for r in self._selection_current.values()),
            sum(bool(r.get("entry_fresh")) for r in self._selection_current.values()),
            len(ranking), dict(reasons),
        )
        return ranking

    def _entry_confirmed(self, leader: Score) -> bool:
        """Aucun passage automatique pour un score FORT."""
        result = getattr(self, "_selection_current", {}).get(leader.ticker, {})
        return bool(
            leader.eligible and result.get("confirmed") and result.get("entry_fresh")
        )

    def _prepare_shadow_ml(
        self, ranking: list[Score], now: datetime, market_return: float
    ) -> None:
        """Classe les candidats avec les modèles ML sans influencer le trade réel."""

        scorer = getattr(self, "_ml_shadow_scorer", None)
        if scorer is None:
            scorer = MLShadowScorer()
            self._ml_shadow_scorer = scorer
        self._ml_shadow_current = {}
        if not scorer.enabled:
            LOGGER.info("ML shadow : aucun modèle disponible pour ce passage.")
            return

        # Une seule requête 1 minute pour tous les candidats afin de reconstruire
        # les quatre variables de timing disponibles au moment du signal.
        minute_frames = getattr(self, "_selection_frames", {})

        rows: list[tuple[Score, dict[str, float | str]]] = []
        signal_minute = now.replace(second=0, microsecond=0)
        heure_decimale = now.hour + now.minute / 60 + now.second / 3600

        for item in ranking:
            snap = item.snapshot
            open_price: float | str = ""
            high_before: float | str = ""
            perf_open_signal: float | str = ""
            perf_max_before: float | str = ""
            frame = minute_frames.get(item.ticker)
            if frame is not None and not frame.empty:
                try:
                    localized = self._localize_market_frame(frame)
                    session = localized.loc[localized.index.date == now.date()]
                    opens = pd.to_numeric(session["Open"], errors="coerce").dropna()
                    before = session.loc[session.index < signal_minute]
                    highs = pd.to_numeric(before["High"], errors="coerce").dropna()
                    if not opens.empty:
                        open_price = float(opens.iloc[0])
                        signal_price = float(snap["price"])
                        if open_price > 0:
                            perf_open_signal = (signal_price / open_price - 1) * 100
                            high_before = (
                                float(highs.max()) if not highs.empty else open_price
                            )
                            perf_max_before = (
                                float(high_before) / open_price - 1
                            ) * 100
                except Exception as exc:
                    LOGGER.debug(
                        "Timing ML indisponible pour %s : %s",
                        item.ticker,
                        exc,
                    )

            features = {
                "SCORE_GLOBAL": item.final,
                "SCORE_QUANTITATIF": item.quantitative,
                "PRIX": snap.get("price", ""),
                "VARIATION_SEANCE": snap.get("return_open_pct", ""),
                "EMA20": snap.get("ema20", ""),
                "EMA50": snap.get("ema50", ""),
                "VWAP": snap.get("vwap", ""),
                "VOLUME_RELATIF": snap.get("volume_ratio", ""),
                "PERF_CAC40": market_return,
                "SURPERF_CAC40": (
                    float(snap.get("return_open_pct", 0)) - market_return
                ),
                "MOMENTUM_15M": snap.get("momentum_15m_pct", ""),
                "RSI14": snap.get("rsi14", ""),
                "ATR_PCT": snap.get("atr_pct", ""),
                "GAP_PCT": snap.get("gap_pct", ""),
                "SCORE_MARCHE": item.market,
                "SCORE_SECTEUR": item.sector_score,
                "SCORE_NEWS": item.news,
                "HEURE_DECIMALE": heure_decimale,
                "PRIX_OUVERTURE": open_price,
                "PERF_OUV_SIGNAL": perf_open_signal,
                "PLUS_HAUT_AVANT_SIGNAL": high_before,
                "PERF_MAX_AVANT_SIGNAL": perf_max_before,
                "NIVEAU": item.level,
                "SECTEUR": item.sector,
            }
            prediction = scorer.predict(features)
            rows.append((item, prediction))

        valid = [
            (item, pred)
            for item, pred in rows
            if item.eligible and pred.get("score_ml_combine", "") != ""
        ]
        valid.sort(
            key=lambda pair: float(pair[1]["score_ml_combine"]), reverse=True
        )
        ml_choice = valid[0][0] if valid else None
        rank_by_ticker = {
            item.ticker: rank for rank, (item, _pred) in enumerate(valid, start=1)
        }

        agent_choice = ranking[0]
        for item, prediction in rows:
            self._ml_shadow_current[item.ticker] = {
                **prediction,
                "rang_ml": rank_by_ticker.get(item.ticker, ""),
                "choix_ml": ml_choice.name if ml_choice else "",
                "choix_agent": agent_choice.name,
                "ml_accord_agent": (
                    "OUI"
                    if ml_choice is not None and ml_choice.ticker == agent_choice.ticker
                    else "NON" if ml_choice is not None else ""
                ),
                "resultat_choix_ml": "",
            }

        if ml_choice is not None:
            LOGGER.info(
                "ML shadow : choix=%s, score=%.2f, choix agent=%s "
                "(aucun impact sur le trade).",
                ml_choice.name,
                float(
                    self._ml_shadow_current[ml_choice.ticker][
                        "score_ml_combine"
                    ]
                ),
                agent_choice.name,
            )

    def _send_daily_summary(self) -> None:
        """Bilan du seul portefeuille paper actif."""

        start = float(self.state["daily_start_capital"])
        end = float(self.state["capital"])
        trade = self.state.get("last_trade")
        ranking = self.state.get("last_ranking", [])
        scans = self.state.get("scan_history", [])
        alerts = self.state.get("alert_history", [])

        leader = ranking[0] if ranking else None
        leader_text = (
            f"{leader['name']} {leader['score']:.1f}/100"
            if leader
            else "aucun classement disponible"
        )
        successful_scans = sum(1 for scan in scans if scan.get("status") == "ok")
        scan_errors = sum(1 for scan in scans if scan.get("status") == "error")
        strong_alerts = sum(1 for alert in alerts if alert.get("level") == "FORT")

        lines = ["📊 BILAN DU JOUR V4.3 — NOUVELLE SELECTION"]
        if trade:
            lines.extend(
                [
                    "",
                    "V4.3 — trade réel paper",
                    f"Action : {trade['name']}",
                    f"Motif : {trade['reason']}",
                    f"Performance brute : {trade['gross_return_pct']:+.2f}%",
                    f"Résultat net : {trade['net_pnl_eur']:+.2f} €",
                ]
            )
        else:
            lines.extend(["", "V4.3 — trade réel paper", "Trade simulé : non"])

        lines.extend(
            [
                "",
                f"Capital V4.3 : {end:.2f} € ({end - start:+.2f} €)",
                f"Dernier leader observé : {leader_text}",
                f"Scans réussis : {successful_scans}",
                f"Erreurs de scan : {scan_errors}",
                f"Alertes fortes : {strong_alerts}",
            ]
        )
        self.notifier.send("\n".join(lines))

        summary = {
            "date": self.state.get("date"),
            "capital_start_eur": start,
            "capital_end_eur": end,
            "net_pnl_eur": end - start,
            "trade_taken": bool(trade),
            "trade": trade,
            "leader": leader,
            "successful_scans": successful_scans,
            "scan_errors": scan_errors,
            "strong_alerts": strong_alerts,
        }
        self.google_sheets.send("summary", **summary)
        self.state["summary_sent"] = True
        self.store.save(self.state)

    def _notify_level_change(
        self, leader: Score, *, entry_time: datetime | None = None
    ) -> None:
        """Journalise aussi le signal exact de chaque entree confirmee."""

        levels = {"NEUTRE": 0, "SURVEILLANCE": 1, "SIGNAL": 2, "FORT": 3}
        current = levels.get(leader.level, 0)
        previous = int(
            self.state.setdefault("alerted_levels", {}).get(leader.ticker, 0)
        )
        will_notify = current > previous and current > 0

        # On conserve exactement la notification Telegram et la gestion des
        # niveaux du moteur de base, sans déclencher l'écriture Sheets de V4.2.
        TradingEngine._notify_level_change(self, leader)

        if not will_notify and entry_time is None:
            return

        alert_time = entry_time or datetime.now(self.timezone)
        suffix = "ENTRY" if entry_time is not None else leader.level
        signal_id = f"{alert_time:%Y%m%d-%H%M%S}-{leader.ticker}-{suffix}"
        snapshot = leader.snapshot

        # Le benchmark est relu uniquement lors d'un changement de niveau,
        # donc sans ajouter de charge à chaque scan. En cas d'indisponibilité,
        # la collecte du signal continue avec des champs CAC laissés vides.
        perf_cac40: float | str = ""
        surperf_cac40: float | str = ""
        try:
            benchmark_frame = self.market_data.download_universe(
                [self.settings.benchmark]
            ).get(self.settings.benchmark)
            if benchmark_frame is not None:
                benchmark_snapshot = build_snapshot(
                    benchmark_frame,
                    alert_time,
                    self.settings.timezone,
                )
                if benchmark_snapshot is not None:
                    perf_cac40 = round(
                        float(benchmark_snapshot["return_open_pct"]), 3
                    )
                    surperf_cac40 = round(
                        float(snapshot["return_open_pct"]) - float(perf_cac40),
                        3,
                    )
        except Exception as exc:
            LOGGER.warning(
                "Contexte CAC 40 indisponible pour le signal %s : %s",
                leader.ticker,
                exc,
            )

        event = {
            "id_signal": signal_id,
            "time": alert_time.isoformat(),
            "ticker": leader.ticker,
            "name": leader.name,
            "score": round(leader.final, 2),
            "quantitative": round(leader.quantitative, 2),
            "level": leader.level,
            "price": round(float(snapshot["price"]), 4),
            "return_open_pct": round(float(snapshot["return_open_pct"]), 3),
            "ema20": round(float(snapshot["ema20"]), 4),
            "ema50": round(float(snapshot["ema50"]), 4),
            "vwap": round(float(snapshot["vwap"]), 4),
            "volume_ratio": round(float(snapshot["volume_ratio"]), 3),
            "eligible": bool(leader.eligible),
            "reasons": ", ".join(leader.reasons),
            # Variables supplémentaires historisées pour le futur ML.
            "perf_cac40": perf_cac40,
            "surperf_cac40": surperf_cac40,
            "momentum_15m": round(float(snapshot["momentum_15m_pct"]), 3),
            "rsi14": round(float(snapshot["rsi14"]), 2),
            "atr_pct": round(float(snapshot["atr_pct"]), 3),
            "gap_pct": round(float(snapshot["gap_pct"]), 3),
            "secteur": leader.sector,
            "score_marche": round(float(leader.market), 2),
            "score_secteur": round(float(leader.sector_score), 2),
            "score_news": round(float(leader.news), 2),
            # Shadow mode : ces champs sont purement analytiques et n'entrent
            # jamais dans la décision d'ouverture de position.
            **getattr(self, "_ml_shadow_current", {}).get(leader.ticker, {}),
        }
        self.state.setdefault("alert_history", []).append(event)
        self.state["alert_history"] = self.state["alert_history"][-80:]
        self.state.setdefault("last_signal_id_by_ticker", {})[
            leader.ticker
        ] = signal_id
        self._remember_signal_for_follow_up(alert_time, leader, signal_id)
        self.store.save(self.state)
        self.google_sheets.send("alert", **event)

    def _finalize_selection_labels(self, now: datetime) -> None:
        """Etiquettes hors decision, pour apprendre sur les candidats non trades."""
        folder = self.settings.state_path.parent
        source = folder / "selection_v43.jsonl"
        target = folder / f"selection_labels_{now:%Y%m%d}.jsonl"
        # Wait until even a delayed feed should contain the forced-exit bar.
        # Retry an incomplete label file on subsequent passes (not every scan).
        ready_at = datetime.combine(
            now.date(), self.settings.forced_exit_time, self.timezone
        ) + timedelta(minutes=25)
        if now < ready_at or not source.exists():
            return
        last_attempt = self.state.get("selection_labels_attempt_at")
        if last_attempt and now - datetime.fromisoformat(last_attempt) < timedelta(
            minutes=10
        ):
            return
        if self.state.get("selection_labels_complete_date") == now.date().isoformat():
            return
        try:
            self.state["selection_labels_attempt_at"] = now.isoformat()
            self.store.save(self.state)
            rows = []
            with source.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if row["scan"].startswith(now.date().isoformat()):
                        rows.append(row)
            if not rows:
                return
            frames = self.market_data.download_universe(
                sorted({row["ticker"] for row in rows}),
                period="1d", interval="1m",
            )
            if not frames:
                return
            bars = {
                ticker: completed_minutes(frame, now)
                for ticker, frame in frames.items()
            }
            # Retain actual minute history for future calibration/replay.
            # Never fill a gap with an invented OHLC bar.
            raw_path = folder / f"selection_bars_{now:%Y%m%d}.csv"
            if bars and any(not frame.empty for frame in bars.values()):
                raw = pd.concat(
                    {
                        ticker: frame for ticker, frame in bars.items()
                        if not frame.empty
                    },
                    names=["ticker", "timestamp"],
                )
                raw.index = pd.MultiIndex.from_arrays(
                    [raw.index.get_level_values(0),
                     raw.index.get_level_values(1).map(lambda x: x.isoformat())],
                    names=["ticker", "timestamp"],
                )
                # Do not replace previously received bars with a partial response.
                if raw_path.exists():
                    prior_raw = pd.read_csv(raw_path, index_col=[0, 1])
                    raw = pd.concat([prior_raw, raw])
                    raw = raw.loc[~raw.index.duplicated(keep="last")]
                for ticker, group in raw.groupby(level=0):
                    frame = group.droplevel(0).copy()
                    frame.index = pd.to_datetime(frame.index, utc=True)
                    bars[ticker] = completed_minutes(frame, now)
                raw_temp = raw_path.with_suffix(".tmp")
                raw.to_csv(raw_temp)
                raw_temp.replace(raw_path)
            previous = {}
            if target.exists():
                with target.open(encoding="utf-8") as handle:
                    for line in handle:
                        old = json.loads(line)
                        if old["label"]["outcome"] != "NO_DATA":
                            previous[(old["scan"], old["ticker"])] = old["label"]
            deadline = datetime.combine(
                now.date(), self.settings.forced_exit_time, self.timezone
            )
            temp = target.with_suffix(".tmp")
            count = 0
            with temp.open("w", encoding="utf-8") as handle:
                for row in rows:
                    observed = datetime.fromisoformat(row["observed_at"])
                    atr = float(row["context"]["atr_pct"])
                    sl = min(
                        self.settings.max_sl_pct,
                        max(self.settings.min_sl_pct,
                            atr * self.settings.atr_sl_multiplier),
                    )
                    label = previous.get((row["scan"], row["ticker"]))
                    if label is None:
                        label = label_trade(
                            bars.get(row["ticker"], pd.DataFrame()),
                            observed, deadline, self.settings.base_tp_pct, sl,
                        )
                    if label["outcome"] != "NO_DATA":
                        count += 1
                    handle.write(json.dumps({
                        **row, "label": label, "label_sl_pct": sl,
                        "label_tp_pct": self.settings.base_tp_pct,
                    }, ensure_ascii=False) + "\n")
            temp.replace(target)
            LOGGER.info("Etiquettes trois barrieres: %d/%d", count, len(rows))
            if count == len(rows):
                self.state["selection_labels_complete_date"] = now.date().isoformat()
                self.store.save(self.state)
        except Exception:
            LOGGER.exception("Etiquettes ML non disponibles pour la seance.")

    def _finalize_signal_tracking(self, now: datetime) -> None:
        """Ajoute au suivi le rang CAC40 et les variables de timing intraday.

        Ces informations sont calculées une seule fois, juste avant le bilan
        journalier, puis injectées dans chaque ligne SUIVI produite par V4.2.
        Elles n'interviennent jamais dans le scoring ni dans la décision de trade.
        """

        self._finalize_selection_labels(now)
        if not any(
            not item.get("sent_to_sheets")
            for item in self.state.get("signal_tracking", [])
        ):
            return
        self._daily_ml_ranking_cache = self._build_daily_ml_ranking(now)
        try:
            super()._finalize_signal_tracking(now)
        finally:
            self._daily_ml_ranking_cache = {}

    def _build_daily_ml_ranking(
        self, now: datetime
    ) -> dict[str, dict[str, float | int]]:
        """Classe le CAC40 sur la performance maximale intraday depuis l'ouverture."""

        tickers = [item.ticker for item in CAC40]
        try:
            frames = self.market_data.download_universe(
                tickers,
                period="1d",
                interval="5m",
            )
        except Exception as exc:
            LOGGER.warning(
                "Classement CAC40 de fin de journée indisponible : %s",
                exc,
            )
            return {}

        performances: list[tuple[str, float]] = []
        for ticker in tickers:
            frame = frames.get(ticker)
            if frame is None or frame.empty:
                continue
            try:
                localized = self._localize_market_frame(frame)
                session = localized.loc[localized.index.date == now.date()]
                if session.empty or "Open" not in session or "High" not in session:
                    continue

                opens = pd.to_numeric(session["Open"], errors="coerce").dropna()
                highs = pd.to_numeric(session["High"], errors="coerce").dropna()
                if opens.empty or highs.empty:
                    continue

                open_price = float(opens.iloc[0])
                if open_price <= 0:
                    continue
                max_price = float(highs.max())
                perf_max = (max_price / open_price - 1) * 100
                performances.append((ticker, perf_max))
            except Exception as exc:
                LOGGER.debug(
                    "Perf max journalière non calculable pour %s : %s",
                    ticker,
                    exc,
                )

        performances.sort(key=lambda item: item[1], reverse=True)
        return {
            ticker: {
                "rang_fin_journee": rank,
                "perf_max_journee": round(perf_max, 3),
            }
            for rank, (ticker, perf_max) in enumerate(performances, start=1)
        }

    def _build_suivi_payload(
        self,
        item: dict[str, Any],
        frame: pd.DataFrame | None,
        now: datetime,
    ) -> dict[str, Any] | None:
        payload = super()._build_suivi_payload(item, frame, now)
        if payload is None:
            return None

        daily = getattr(self, "_daily_ml_ranking_cache", {}).get(item["ticker"], {})
        payload["rang_fin_journee"] = daily.get("rang_fin_journee", "")
        payload["perf_max_journee"] = daily.get("perf_max_journee", "")

        # Les nouvelles variables sont purement analytiques. Elles permettent de
        # mesurer si le moteur détecte une action avant ou après l'essentiel de
        # son mouvement haussier journalier.
        if frame is None or frame.empty:
            return payload

        try:
            signal_time = datetime.fromisoformat(item["signal_time"]).astimezone(
                self.timezone
            )
            signal_price = float(item["price_signal"])
            session = frame.loc[frame.index.date == signal_time.date()].copy()
            if session.empty or signal_price <= 0:
                return payload

            opens = (
                pd.to_numeric(session["Open"], errors="coerce").dropna()
                if "Open" in session
                else pd.Series(dtype=float)
            )
            highs = (
                pd.to_numeric(session["High"], errors="coerce").dropna()
                if "High" in session
                else pd.Series(dtype=float)
            )
            if opens.empty or highs.empty:
                return payload

            open_price = float(opens.iloc[0])
            if open_price <= 0:
                return payload

            # Une bougie 1 minute est horodatée au début de sa minute. Pour
            # PLUS_HAUT_AVANT_SIGNAL, on exclut volontairement la minute du
            # signal afin de ne pas utiliser un plus haut éventuellement atteint
            # quelques secondes après le déclenchement du signal.
            signal_minute = signal_time.replace(second=0, microsecond=0)
            before = session.loc[session.index < signal_minute]
            after = session.loc[session.index >= signal_time]

            before_highs = (
                pd.to_numeric(before["High"], errors="coerce").dropna()
                if not before.empty and "High" in before
                else pd.Series(dtype=float)
            )
            after_highs = (
                pd.to_numeric(after["High"], errors="coerce").dropna()
                if not after.empty and "High" in after
                else pd.Series(dtype=float)
            )

            plus_haut_avant = (
                float(before_highs.max()) if not before_highs.empty else open_price
            )
            plus_haut_apres = (
                float(after_highs.max()) if not after_highs.empty else ""
            )
            daily_high = float(highs.max())
            high_time = highs.idxmax()

            perf_ouv_signal = (signal_price / open_price - 1) * 100
            perf_max_avant = (plus_haut_avant / open_price - 1) * 100
            perf_max_apres: float | str = ""
            if plus_haut_apres != "":
                perf_max_apres = (float(plus_haut_apres) / signal_price - 1) * 100

            # On calcule ici le mouvement journalier sur les mêmes données 1 min
            # que les variables avant/après signal. Cela évite un ratio incohérent
            # si le cache CAC40 de fin de journée provient d'une série 5 minutes.
            perf_max_journee_1m = (daily_high / open_price - 1) * 100
            mouvement_consomme: float | str = ""
            if perf_max_journee_1m > 0:
                mouvement_consomme = min(
                    100.0,
                    max(0.0, perf_max_avant) / perf_max_journee_1m * 100,
                )

            payload.update(
                {
                    "prix_ouverture": round(open_price, 4),
                    "perf_ouv_signal": round(perf_ouv_signal, 3),
                    "plus_haut_avant_signal": round(plus_haut_avant, 4),
                    "perf_max_avant_signal": round(perf_max_avant, 3),
                    "plus_haut_apres_signal": (
                        round(float(plus_haut_apres), 4)
                        if plus_haut_apres != ""
                        else ""
                    ),
                    "perf_max_apres_signal": (
                        round(float(perf_max_apres), 3)
                        if perf_max_apres != ""
                        else ""
                    ),
                    "heure_plus_haut": high_time.strftime("%H:%M:%S"),
                    "mouvement_consomme_pct": (
                        round(float(mouvement_consomme), 1)
                        if mouvement_consomme != ""
                        else ""
                    ),
                }
            )
        except Exception as exc:
            LOGGER.warning(
                "Variables ML intraday non calculables pour %s : %s",
                item.get("ticker", "?"),
                exc,
            )

        return payload

    def _open_position(self, now: datetime, score: Score) -> None:
        """Revalide le prix minute; aucun repli sur une cotation obsolete."""
        result = getattr(self, "_selection_current", {}).get(score.ticker, {})
        if (
            not score.eligible or not result.get("confirmed")
            or not result.get("entry_fresh") or self.state.get("entry_taken")
            or self.state.get("position")
        ):
            return
        try:
            frame = self.market_data.download_universe(
                [score.ticker], period="1d", interval="1m"
            ).get(score.ticker)
            decision_time = datetime.now(self.timezone)
            bars = completed_minutes(frame, decision_time)
            if bars.empty:
                return
            age = (
                decision_time - bars.index[-1] - pd.Timedelta(minutes=1)
            ).total_seconds()
            entry = float(bars["Close"].iloc[-1])
            drift = abs(entry / float(result["price"]) - 1) * 100
            selected_at = pd.Timestamp(result["timestamp"]) + pd.Timedelta(minutes=1)
            selection_age = (decision_time - selected_at).total_seconds()
            if (
                age > MAX_ENTRY_AGE_SECONDS or not 0 <= selection_age <= 300
                or not isfinite(entry) or entry <= 0 or not isfinite(drift)
                or drift > 0.15 or decision_time.time() > self.settings.last_scan_time
            ):
                LOGGER.info(
                    "Entree refusee %s : age %.0fs, ecart %.3f%%.",
                    score.ticker, age, drift,
                )
                return
        except Exception:
            LOGGER.exception("Prix d'entree non verifiable pour %s", score.ticker)
            return
        snapshot_price = score.snapshot["price"]
        score.snapshot["price"] = entry
        try:
            self._notify_level_change(score, entry_time=decision_time)
            super()._open_position(decision_time, score)
        finally:
            score.snapshot["price"] = snapshot_price
