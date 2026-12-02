from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import alert
from app.data import FetchResult
from app.drivers import backdrop, build_drivers, day_label, diagnose
from app.models import InputStatus, Preliminary
from app.snapshot import (
    HISTORY_LIMIT,
    load_krx_cache,
    load_sec_cache,
    resolve_status,
    save_krx_cache,
    save_sec_cache,
    write_outputs,
)
from app.today import stress
from tests.sec_fixture import sec_cache
from tests.test_regime import calm

DATES = {"y10": "2026-10-13", "vix": "2026-10-13", "soxx": "2026-10-13", "igv": "2026-10-13"}


def features(**overrides: object):  # type: ignore[no-untyped-def]
    f = calm(**overrides)
    f.dates = dict(DATES)
    return f


def states(**overrides: object) -> dict[str, str]:
    return {d.key: d.state for d in build_drivers(features(**overrides), {})}


def test_drivers_quiet_in_calm_market() -> None:
    assert states() == {"liquidity": "QUIET", "risk_off": "QUIET", "semis": "QUIET"}


def test_high_yield_level_alone_does_not_activate_liquidity() -> None:
    """First live read: 10Y 5.22% but falling. A level can't explain a one-day move."""
    assert states(tnx_pct=5.22, tnx_pctile=95.0, tnx_chg_1d_bps=-2.3, tnx_delta_z=-0.8)["liquidity"] == "QUIET"


def test_yield_jump_activates_liquidity() -> None:
    assert states(tnx_chg_1d_bps=12.0)["liquidity"] == "ACTIVE"


def test_levels_never_trigger() -> None:
    """VIX above 20 and SOXX RSI below 40 are backdrop: they describe weeks, not the session."""
    assert states(vix=28.0, soxx_rsi=30.0) == {"liquidity": "QUIET", "risk_off": "QUIET", "semis": "QUIET"}


def test_same_session_moves_trigger() -> None:
    assert states(vix_chg_1d_pct=14.0)["risk_off"] == "ACTIVE"
    assert states(soxx_return_z=-2.0)["semis"] == "ACTIVE"
    assert states(soxx_chg_1d_pct=-4.5, soxx_return_z=-1.0)["semis"] == "ACTIVE"  # the floor
    assert states(soxx_chg_1d_pct=2.1, soxx_return_z=1.4, soxx_rsi=39.0)["semis"] == "QUIET"  # Oct 21: an up day


def test_funding_is_backdrop_not_a_driver() -> None:
    """Its first shape, a same-day card, fired on 3 of 63 semis drops in the replay. Funding
    pressure builds over weeks, so it is a 20-session level and lives in the backdrop."""
    f = features(
        funding_excess_20d_pct=-14.2, funding_rank=8.0, funding_basket_20d_pct=-22.4, funding_soxx_20d_pct=-6.1
    )
    drivers = build_drivers(f, {})
    assert [d.key for d in drivers] == ["liquidity", "risk_off", "semis"] and all(d.counted for d in drivers)
    text = backdrop(f)
    assert "Debt-funded AI names (CRWV, ORCL, NBIS) are -14.2 pts against what chips explain" in text
    assert "(-22% vs SOXX -6%)" in text and "lower than 92% of the past year's readings" in text
    assert "Debt-funded" not in diagnose(f, drivers) and "Debt-funded" not in backdrop(features())


def test_a_yield_jump_counts_only_when_chips_fell_with_it() -> None:
    """Nov 10, 2026: 10Y +12 bps, SOXX -0.1%, and the page read Elevated."""
    f = features(tnx_chg_1d_bps=12.0, soxx_chg_1d_pct=-0.1)
    drivers = build_drivers(f, {})
    assert next(d for d in drivers if d.key == "liquidity").state == "ACTIVE"  # the card still says it jumped
    s = stress(f, drivers)
    assert s.level == "CALM" and any("not counted" in r for r in s.reasons)
    assert "Chips didn't fall with yields" in diagnose(f, drivers)
    f = features(tnx_chg_1d_bps=12.0, soxx_chg_1d_pct=-2.0)
    assert stress(f, build_drivers(f, {})).level == "ELEVATED"
    f = features(tnx_chg_1d_bps=12.0, soxx_chg_1d_pct=None, soxx_return_z=None)
    assert stress(f, build_drivers(f, {})).level == "UNKNOWN"  # can't tell without the chip move


def test_missing_vix_is_unknown_not_quiet() -> None:
    assert states(vix_chg_1d_pct=None)["risk_off"] == "UNKNOWN"


def test_day_label_has_no_platform_specific_format() -> None:
    assert day_label("2026-10-05") == "Mon Oct 5"


def test_diagnosis_dates_the_move_and_names_same_session_drivers() -> None:
    f = features(vix_chg_1d_pct=18.0, soxx_chg_1d_pct=-4.6, soxx_return_z=-2.4, igv_chg_1d_pct=-1.0)
    text = diagnose(f, build_drivers(f, {}))
    assert text.startswith("Semis fell 4.6% on Tue Oct 13; software fell 1.0%.")
    assert "volatility spike (VIX +18%)" in text and "semis sell-off (SOXX -4.6%, a -2.4σ move)" in text
    assert "liquidity" not in text


def test_weak_momentum_on_an_up_day_is_backdrop_only() -> None:
    """Oct 21 live read: SOXX +2.1% with RSI 39 was listed as a same-session 'breakdown'."""
    f = features(soxx_rsi=39.0, soxx_chg_1d_pct=2.1, igv_chg_1d_pct=1.8)
    text = diagnose(f, build_drivers(f, {}))
    assert text.startswith("Semis rose 2.1% on Tue Oct 13; software rose 1.8%.")
    assert "Nothing unusual moved this session" in text and "RSI" not in text
    assert "SOXX RSI 39, below 40: chip momentum is weak." in backdrop(f)


def test_a_chips_only_selloff_points_at_chip_news() -> None:
    f = features(soxx_chg_1d_pct=-5.2, soxx_return_z=-2.8)
    text = diagnose(f, build_drivers(f, {}))
    assert "Moved this session: semis sell-off (SOXX -5.2%, a -2.8σ move)." in text
    assert "look at chip or AI news" in text


def test_first_live_read_no_longer_blames_the_level() -> None:
    f = features(tnx_pct=5.22, tnx_pctile=95.0, tnx_chg_1d_bps=-2.3, tnx_delta_z=-0.8, soxx_chg_1d_pct=-2.6)
    text = diagnose(f, build_drivers(f, {}))
    assert "5.22" not in text and "Nothing unusual moved this session" in text
    assert "5.22%" in backdrop(f)


def test_diagnosis_flags_rates_a_session_behind_stocks() -> None:
    f = features(soxx_chg_1d_pct=-2.6)
    f.dates["y10"] = "2026-10-09"
    text = diagnose(f, build_drivers(f, {}))
    assert "The official 10Y close for Tue Oct 13 isn't in yet; Fri Oct 9's isn't used for today's read." in text
    assert "Couldn't check: yields jumped" in text


def test_diagnosis_on_a_bond_holiday_says_yields_did_not_move() -> None:
    """Veterans Day: stocks trade, Treasuries don't. The 10Y's last close is Tuesday's."""
    f = features(soxx_chg_1d_pct=-2.6)
    f.dates.update({"soxx": "2026-11-11", "vix": "2026-11-11", "igv": "2026-11-11", "y10": "2026-11-10"})
    drivers = build_drivers(f, {})
    assert next(d for d in drivers if d.key == "liquidity").state == "QUIET"
    assert "The bond market was closed Wed Nov 11, so yields didn't move." in diagnose(f, drivers)


def test_preliminary_attached_to_metric() -> None:
    prelim = Preliminary(value=5.20, date="2026-10-14", source="Yahoo")
    status = InputStatus(
        key="y10",
        label="10Y",
        status="VERIFIED",
        value=5.22,
        date="2026-10-13",
        source="U.S. Treasury",
        preliminary=prelim,
    )
    drivers = build_drivers(features(), {"y10": status})
    level = next(m for m in drivers[0].metrics if "backdrop" in m.label)
    assert level.preliminary == prelim


@pytest.mark.parametrize(
    ("effr", "two_year", "expected"),
    [(3.88, 4.80, "hikes, not cuts"), (4.33, 3.80, "points to cuts"), (4.33, 4.30, "no move is priced")],
)
def test_backdrop_policy_lean(effr: float, two_year: float, expected: str) -> None:
    f = features(effr_pct=effr, bill_3m_pct=two_year, effr_minus_3m_pct=effr - two_year)
    assert expected in backdrop(f)


def test_backdrop_reads_policy_from_the_two_year_when_it_is_in() -> None:
    """The 3-month bill spans a meeting or two; the 2Y spans the path."""
    f = features(effr_pct=3.88, y2_pct=4.55, effr_minus_2y_pct=3.88 - 4.55)
    text = backdrop(f)
    assert "2Y at 4.55% vs fed funds 3.88%, which points to hikes, not cuts." in text and "3-month bill" not in text


def test_resolve_status_falls_back_to_previous_snapshot(tmp_path: Path, calm_market: dict[str, FetchResult]) -> None:
    live = resolve_status(calm_market, None, tmp_path)
    write_outputs(live, tmp_path / "state", tmp_path / "site")
    stale = resolve_status(None, "ConnectError: down", tmp_path / "state")
    assert stale.stale and stale.phase == live.phase
    assert stale.data_quality is not None and stale.data_quality.status == "STALE"


def test_resolve_status_exits_with_nothing_to_show(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        resolve_status(None, "down", tmp_path)


def test_history_appends_live_skips_stale_and_caps(tmp_path: Path, calm_market: dict[str, FetchResult]) -> None:
    state, site = tmp_path / "state", tmp_path / "site"
    state.mkdir()
    (state / "history.json").write_text(json.dumps([{"as_of": "old"}] * HISTORY_LIMIT))
    live = resolve_status(calm_market, None, state)
    history = write_outputs(live, state, site)
    assert len(history) == HISTORY_LIMIT and history[-1]["as_of"] == live.as_of
    assert history[-1]["data_quality"] == "OK"

    stale = resolve_status(None, "down", state)
    assert write_outputs(stale, state, site)[-1]["as_of"] == live.as_of
    assert (site / "index.html").exists() and json.loads((site / "regime.json").read_text())["stale"]
    assert (site / "apple-touch-icon.png").exists() and (site / "favicon-32.png").exists()


def test_krx_cache_roundtrip(tmp_path: Path) -> None:
    cache = {"kospi@krx": {"20261013": 6384.24, "20261009": None}}
    save_krx_cache(tmp_path, cache)
    assert load_krx_cache(tmp_path) == cache
    assert load_krx_cache(tmp_path / "missing") == {}


def test_alert_silent_when_clean(tmp_path: Path, calm_market: dict[str, FetchResult]) -> None:
    status = resolve_status(calm_market, None, tmp_path)
    assert alert.build_message(json.loads(status.model_dump_json()), "test") is None


def test_alert_lists_warnings_when_degraded(tmp_path: Path, calm_market: dict[str, FetchResult]) -> None:
    calm_market["soxx@alpaca"] = FetchResult("soxx@alpaca", "SOXX", "alpaca", None, "HTTPStatusError: 403")
    status = resolve_status(calm_market, None, tmp_path)
    message = alert.build_message(json.loads(status.model_dump_json()), "Regime (close)")
    assert message is not None and message.startswith("Regime read DEGRADED (Regime (close))")
    assert "SOXX close unavailable" in message


def _run_alert(
    tmp_path: Path, payload: dict | None, state: dict | None, history: list | None = None
) -> tuple[int, dict]:
    site = tmp_path / "site"
    site.mkdir(exist_ok=True)
    regime = site / "regime.json"
    if payload is not None:
        regime.write_text(json.dumps(payload))
    if history is not None:
        (site / "history.json").write_text(json.dumps(history))
    state_path = tmp_path / "state" / "pheme_state.json"
    if state is not None:
        state_path.parent.mkdir(exist_ok=True)
        state_path.write_text(json.dumps(state))
    code = alert.main([str(regime), str(state_path)])
    return code, json.loads(state_path.read_text())


def test_alert_posts_once_when_clean_again(
    tmp_path: Path,
    calm_market: dict[str, FetchResult],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dec 2, 2026: after the Treasury fix the channel's last word was still DEGRADED."""
    monkeypatch.delenv("DISCORD_PHEME_WEBHOOK", raising=False)
    clean = json.loads(resolve_status(calm_market, None, tmp_path).model_dump_json())
    _, state = _run_alert(tmp_path, clean, {"status": "DEGRADED", "since": "Dec 1, 4:41 PM ET"})
    out = capsys.readouterr().out
    assert "back to clean" in out and "Was DEGRADED since Dec 1, 4:41 PM ET" in out
    assert state["status"] == "OK"
    _run_alert(tmp_path, clean, None)  # the next clean read: silent again
    assert "nothing to post" in capsys.readouterr().out


def test_alert_degraded_keeps_its_start_time(
    tmp_path: Path, calm_market: dict[str, FetchResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DISCORD_PHEME_WEBHOOK", raising=False)
    calm_market["soxx@alpaca"] = FetchResult("soxx@alpaca", "SOXX", "alpaca", None, "HTTPStatusError: 403")
    bad = json.loads(resolve_status(calm_market, None, tmp_path).model_dump_json())
    _, first = _run_alert(tmp_path, bad, {"status": "OK", "since": None})
    assert first["status"] == "DEGRADED" and first["since"]
    _, second = _run_alert(tmp_path, bad, None)
    assert second == first


def test_alert_failed_run_then_clean_posts_recovery(
    tmp_path: Path,
    calm_market: dict[str, FetchResult],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DISCORD_PHEME_WEBHOOK", raising=False)
    _, state = _run_alert(tmp_path, None, {"status": "OK", "since": None})
    assert state["status"] == "FAILED"
    clean = json.loads(resolve_status(calm_market, None, tmp_path).model_dump_json())
    _run_alert(tmp_path, clean, None)
    assert "Was FAILED" in capsys.readouterr().out


def test_alert_without_state_falls_back_to_history(
    tmp_path: Path,
    calm_market: dict[str, FetchResult],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DISCORD_PHEME_WEBHOOK", raising=False)
    clean = json.loads(resolve_status(calm_market, None, tmp_path).model_dump_json())
    history = [{"as_of": "2026-12-01T21:41:00Z", "data_quality": "DEGRADED"}, {"as_of": "now", "data_quality": "OK"}]
    _run_alert(tmp_path, clean, None, history)
    assert "back to clean" in capsys.readouterr().out


def test_alert_on_missing_read() -> None:
    assert "FAILED" in (alert.build_message(None, "Regime (morning)") or "")


def test_alert_refuses_non_discord_webhook() -> None:
    with pytest.raises(ValueError):
        alert.post("https://discordapp.com/api/webhooks/x", "hi")


def test_sec_cache_roundtrip(tmp_path: Path) -> None:
    cache = sec_cache()
    save_sec_cache(tmp_path, cache)
    assert load_sec_cache(tmp_path) == json.loads(json.dumps(cache))
    assert load_sec_cache(tmp_path / "missing") == {}


def test_published_read_carries_cycle_and_today(tmp_path: Path, calm_market: dict[str, FetchResult]) -> None:
    status = resolve_status(calm_market, None, tmp_path, sec_cache=sec_cache())
    assert (status.phase, status.phase_id, status.risk_level) == ("Buildout", 1, "CALM")
    assert status.cycle is not None and status.cycle.since == "Q1 2026"
    assert status.today is not None and status.tally is not None
    row = write_outputs(status, tmp_path / "state", tmp_path / "site")[-1]
    assert row["phase"] == "Buildout" and row["cycle_through"] == "Q2 2026" and row["risk"] == "CALM"


def test_old_snapshot_still_loads_as_stale(tmp_path: Path) -> None:
    """regime.json written by the previous version (rules, matrix, confidence) must still parse."""
    state = tmp_path / "state"
    state.mkdir()
    old = {
        "phase": "Phase 2: Valuation Digestion & Liquidity Squeeze",
        "risk_level": "HIGH",
        "liquidity_squeeze": True,
        "semi_rsi": 48.0,
        "tnx_yield": 5.2,
        "actionable_summary": "x",
        "phase_id": 2,
        "confidence": "FULL",
        "as_of": "2026-10-14T10:01:00+00:00",
        "matrix": {"macro_liquidity": "SQUEEZE"},
        "rules": [],
        "telemetry": [],
        "inputs": {},
        "sources": [],
        "notes": [],
    }
    (state / "regime.json").write_text(json.dumps(old))
    stale = resolve_status(None, "down", state)
    assert stale.stale and stale.cycle is None
