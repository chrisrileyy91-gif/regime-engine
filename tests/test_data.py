from __future__ import annotations

import httpx
import pandas as pd
import pytest
import respx

import app.data as data
from app.data import (
    DataError,
    bill_bond_equivalent,
    fetch_all,
    fetch_krx,
    parse_alpaca_bars,
    parse_cboe_csv,
    parse_cboe_history,
    parse_cboe_quote,
    parse_eodhd_eod,
    parse_krx_kospi,
    parse_krx_samsung,
    parse_nyfed_effr,
    parse_treasury_csv,
    parse_yahoo_chart,
    redact,
)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0, 0.0))


# Three sessions at 13:30 UTC (one null close), plus a duplicate intraday bar on the last date.
YAHOO_PAYLOAD = {
    "chart": {
        "result": [
            {
                "meta": {"gmtoffset": -14400},
                "timestamp": [1760016600, 1760103000, 1760275800, 1760290000],
                "indicators": {"quote": [{"close": [4.11, None, 4.05, 4.07]}]},
            }
        ],
        "error": None,
    }
}

TREASURY_CSV = (
    'Date,"1 Mo","3 Mo","2 Yr","10 Yr","30 Yr"\n'
    "10/09/2026,4.13,4.25,4.80,5.24,5.60\n"
    "10/08/2026,4.14,4.23,4.75,5.22,5.60\n"
    "10/07/2026,4.07,4.22,4.77,5.28,5.67\n"
)


def test_parse_yahoo_drops_nulls_and_duplicate_live_bar() -> None:
    s, appended = parse_yahoo_chart(YAHOO_PAYLOAD)
    assert list(s.round(2)) == [4.11, 4.07] and not appended
    assert s.index.is_monotonic_increasing and not s.index.has_duplicates


def test_parse_yahoo_appends_newer_live_quote() -> None:
    payload = {"chart": {"result": [dict(YAHOO_PAYLOAD["chart"]["result"][0])]}}  # type: ignore[index]
    payload["chart"]["result"][0]["meta"] = {
        "gmtoffset": -14400,
        "regularMarketPrice": 4.2,
        "regularMarketTime": 1760385600,
    }
    s, appended = parse_yahoo_chart(payload)
    assert appended and s.iloc[-1] == 4.2 and s.index[-1] > s.index[-2]


def test_parse_yahoo_error_raises() -> None:
    with pytest.raises(DataError):
        parse_yahoo_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})


def test_parse_treasury_two_years_sorted() -> None:
    older = 'Date,"3 Mo","10 Yr"\n12/31/2025,4.10,4.55\n'
    out = parse_treasury_csv([TREASURY_CSV, older])
    assert list(out["y10@treasury"]) == [4.55, 5.28, 5.22, 5.24]
    assert out["t3m@treasury"].iloc[-1] == 4.25


def test_parse_treasury_reads_the_six_month_and_one_year() -> None:
    text = 'Date,"3 Mo","6 Mo","1 Yr","2 Yr","10 Yr"\n11/20/2026,4.32,4.40,4.50,4.63,4.91\n'
    out = parse_treasury_csv([text])
    assert float(out["y6m@treasury"].iloc[-1]) == 4.40 and float(out["y1@treasury"].iloc[-1]) == 4.50
    assert "y6m@treasury" not in parse_treasury_csv([TREASURY_CSV])  # absent column: skipped, not an error


def test_parse_treasury_missing_column_raises() -> None:
    with pytest.raises(DataError):
        parse_treasury_csv(['Date,"5 Yr"\n10/09/2026,5.02\n'])


def test_parse_cboe_csv_vix() -> None:
    s = parse_cboe_csv(
        "DATE,OPEN,HIGH,LOW,CLOSE\n10/12/2026,15.1,16.0,14.9,15.21\n10/13/2026,15.2,15.9,15.0,15.27\n", "VIX"
    )
    assert s.iloc[-1] == 15.27 and str(s.index[-1].date()) == "2026-10-13"


def test_parse_cboe_csv_rates_are_closes_only_and_scaled() -> None:
    # Shape of TNX_History.csv as served Nov 20, 2026 (DATE,TNX; last row Nov 19 = 50.52).
    s = parse_cboe_csv("DATE,TNX\n11/18/2026,50.660000\n11/19/2026,50.520000\n", "TNX", 10.0)
    assert list(s) == pytest.approx([5.066, 5.052]) and str(s.index[-1].date()) == "2026-11-19"
    with pytest.raises(DataError):
        parse_cboe_csv("DATE,TYX\n11/19/2026,51.0\n", "TNX", 10.0)


# Shapes copied from the live Cboe responses fetched 2026-10-13 (20:37 ET).
TNX_QUOTE = {
    "timestamp": "2026-10-14 00:37:22",
    "data": {
        "symbol": "^TNX",
        "current_price": 52.17,
        "close": 52.17,
        "last_trade_time": "2026-10-13T13:59:55.419000-05:00",
    },
}
VIX_QUOTE = {"data": {"close": 15.27, "last_trade_time": "2026-10-13T16:15:01"}}


def test_parse_cboe_history_scales_tnx() -> None:
    payload = {"data": [{"date": "2026-10-08", "close": "52.200000"}, {"date": "2026-10-09", "close": "52.400000"}]}
    s = parse_cboe_history(payload, 10.0)
    assert list(s) == pytest.approx([5.22, 5.24])


def test_cboe_quote_after_session_is_the_close() -> None:
    day, value = parse_cboe_quote(TNX_QUOTE, 10.0, "14:55") or (None, None)
    assert str(day.date()) == "2026-10-13" and value == pytest.approx(5.217)  # type: ignore[union-attr]
    day, value = parse_cboe_quote(VIX_QUOTE, 1.0, "16:14") or (None, None)
    assert str(day.date()) == "2026-10-13" and value == 15.27  # type: ignore[union-attr]


def test_cboe_quote_intraday_or_overnight_is_ignored() -> None:
    overnight = {"data": {"close": 16.0, "last_trade_time": "2026-10-14T05:59:00"}}
    intraday = {"data": {"close": 52.0, "last_trade_time": "2026-10-13T11:00:00-05:00"}}  # 12:00 ET
    assert parse_cboe_quote(overnight, 1.0, "16:14") is None
    assert parse_cboe_quote(intraday, 10.0, "14:55") is None


def test_bill_discount_to_bond_equivalent() -> None:
    # 4.15% discount on a 91-day bill = 4.252% bond-equivalent (365*d / (360 - 91*d)).
    assert bill_bond_equivalent(4.15) == pytest.approx(4.2523, abs=1e-4)


def test_parse_eodhd_eod() -> None:
    s = parse_eodhd_eod([{"date": "2026-10-13", "close": 6384.24}, {"date": "2026-10-14", "close": "NA"}])
    assert list(s) == [6384.24]


def test_redact_strips_secret_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EODHD_API_KEY", "supersecret123")
    assert redact("GET https://eodhd.com/api/eod/X?api_token=supersecret123 failed") == (
        "GET https://eodhd.com/api/eod/X?api_token=*** failed"
    )


def test_parse_nyfed_effr_filters_type() -> None:
    payload = {
        "refRates": [
            {
                "effectiveDate": "2026-10-09",
                "type": "EFFR",
                "percentRate": 3.88,
                "targetRateFrom": 3.75,
                "targetRateTo": 4.0,
            },
            {
                "effectiveDate": "2026-10-08",
                "type": "EFFR",
                "percentRate": 3.88,
                "targetRateFrom": 3.75,
                "targetRateTo": 4.0,
            },
            {"effectiveDate": "2026-10-09", "type": "OBFR", "percentRate": 3.87},
        ]
    }
    s = parse_nyfed_effr(payload)
    assert list(s) == [3.88, 3.88] and str(s.index[-1].date()) == "2026-10-09"


def test_nyfed_effr_outside_target_range_raises() -> None:
    payload = {
        "refRates": [
            {
                "effectiveDate": "2026-10-09",
                "type": "EFFR",
                "percentRate": 38.8,
                "targetRateFrom": 3.75,
                "targetRateTo": 4.0,
            }
        ]
    }
    with pytest.raises(DataError):
        parse_nyfed_effr(payload)


def test_parse_alpaca_bars_uses_new_york_date() -> None:
    pages = [{"bars": {"SOXX": [{"t": "2026-10-13T04:00:00Z", "c": 251.3}, {"t": "2026-10-12T04:00:00Z", "c": 258.0}]}}]
    s = parse_alpaca_bars(pages, "SOXX")
    assert list(s) == [258.0, 251.3] and str(s.index[-1].date()) == "2026-10-13"


def test_parse_krx_rows() -> None:
    idx = {
        "OutBlock_1": [{"IDX_NM": "코스피 200", "CLSPRC_IDX": "850.10"}, {"IDX_NM": "코스피", "CLSPRC_IDX": "6,384.24"}]
    }
    sto = {"OutBlock_1": [{"ISU_CD": "000660", "TDD_CLSPRC": "190000"}, {"ISU_CD": "005930", "TDD_CLSPRC": "61,200"}]}
    assert parse_krx_kospi(idx) == 6384.24
    assert parse_krx_samsung(sto) == 61200.0
    assert parse_krx_kospi({"OutBlock_1": []}) is None


@respx.mock
async def test_retry_then_success_on_429() -> None:
    route = respx.get("https://markets.newyorkfed.org/api/rates/unsecured/effr/last/60.json").mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(
                200, json={"refRates": [{"effectiveDate": "2026-10-09", "type": "EFFR", "percentRate": 3.88}]}
            ),
        ]
    )
    async with httpx.AsyncClient() as client:
        result = await data.fetch_nyfed(client)
    assert result.ok and route.call_count == 2


@respx.mock
async def test_yahoo_falls_back_to_second_host() -> None:
    respx.get(url__regex=r"https://query1\.finance\.yahoo\.com/.*").mock(return_value=httpx.Response(503))
    respx.get(url__regex=r"https://query2\.finance\.yahoo\.com/.*").mock(
        return_value=httpx.Response(200, json=YAHOO_PAYLOAD)
    )
    async with httpx.AsyncClient() as client:
        result = await data.fetch_yahoo(client, "vix@yahoo", "^VIX")
    assert result.ok and any("backup host" in d for d in result.details)


@respx.mock
async def test_fetch_all_isolates_failures_and_reports_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "KRX_API_KEY", "EODHD_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    history = {"data": [{"date": "2026-10-09", "close": "52.4"}]}
    respx.get(url__regex=r"https://query[12]\.finance\.yahoo\.com/.*").mock(
        return_value=httpx.Response(200, json=YAHOO_PAYLOAD)
    )
    respx.get(url__startswith="https://home.treasury.gov/").mock(return_value=httpx.Response(200, text=TREASURY_CSV))
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/historical/_TNX\.json").mock(
        return_value=httpx.Response(200, json=history)
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/quotes/_TNX\.json").mock(
        return_value=httpx.Response(200, json=TNX_QUOTE)
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/historical/_IRX\.json").mock(return_value=httpx.Response(500))
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*IRX_History\.csv").mock(return_value=httpx.Response(500))
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/historical/_VIX\.json").mock(return_value=httpx.Response(404))
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*VIX_History\.csv").mock(
        return_value=httpx.Response(200, text="DATE,CLOSE\n10/12/2026,15.21\n")
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/quotes/_VIX\.json").mock(
        return_value=httpx.Response(200, json=VIX_QUOTE)
    )
    respx.get(url__startswith="https://markets.newyorkfed.org/").mock(return_value=httpx.Response(404))
    results = await fetch_all()
    tnx = results["y10@cboe"]
    assert tnx.ok and tnx.series is not None and tnx.series.iloc[-1] == pytest.approx(5.217)
    assert str(tnx.series.index[-1].date()) == "2026-10-13"  # same-day official close from the quote
    vix = results["vix@cboe"]
    assert vix.ok and vix.series is not None and list(vix.series) == [15.21, 15.27]
    assert not results["t3m@cboe"].ok and not results["effr@nyfed"].ok
    assert results["y10@treasury"].ok and "dxy@ecb" not in results
    for key in ("soxx@alpaca", "kospi@krx", "kospi@eodhd", "crwv@alpaca"):
        assert "not configured" in (results[key].error or ""), key


@respx.mock
async def test_krx_uses_and_extends_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KRX_API_KEY", "test-key")
    monkeypatch.setattr(data, "KRX_HISTORY_SESSIONS", 3)
    calls: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.headers["AUTH_KEY"] == "test-key"  # header, never the URL
        day = request.url.params["basDd"]
        calls.append(day)
        if "kospi" in request.url.path:
            return httpx.Response(200, json={"OutBlock_1": [{"IDX_NM": "코스피", "CLSPRC_IDX": "6,000.00"}]})
        return httpx.Response(200, json={"OutBlock_1": [{"ISU_CD": "005930", "TDD_CLSPRC": "60,000"}]})

    respx.get(url__startswith="https://data-dbg.krx.co.kr/").mock(side_effect=answer)
    cache: dict = {}
    async with httpx.AsyncClient() as client:
        first = await fetch_krx(client, cache)
        n_first = len(calls)
        second = await fetch_krx(client, cache)
    assert all(r.ok for r in first + second)
    assert n_first > 0 and len(calls) == n_first  # second run served from cache
    assert "AUTH_KEY" not in str(calls)


def test_krx_candidate_dates_skip_weekends() -> None:
    days = data.krx_candidate_dates(pd.Timestamp("2026-10-14"), 5)
    assert days[0] == "20261013" and all(pd.Timestamp(d).weekday() < 5 for d in days)


@respx.mock
async def test_treasury_failure_reports_every_key(monkeypatch) -> None:
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    respx.get(url__startswith="https://home.treasury.gov/").mock(return_value=httpx.Response(404))
    async with httpx.AsyncClient() as client:
        results = await data.fetch_treasury(client)
    assert sorted(r.key for r in results) == [
        "t3m@treasury",
        "y10@treasury",
        "y1@treasury",
        "y2@treasury",
        "y6m@treasury",
    ]
    assert not any(r.ok for r in results)


@respx.mock
async def test_treasury_one_year_failing_keeps_the_other(monkeypatch) -> None:
    """Dec 1, 2026: the 2025 file 404'd and took the 2026 file (and the 3M bill) down with it."""
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    year = data.datetime.now(data.timezone.utc).year

    def answer(request: httpx.Request) -> httpx.Response:
        if f"/{year - 1}/" in request.url.path or "/pages/xml" in request.url.path:  # both paths down
            return httpx.Response(404)
        return httpx.Response(200, text=TREASURY_CSV)

    respx.get(url__startswith="https://home.treasury.gov/").mock(side_effect=answer)
    async with httpx.AsyncClient() as client:
        results = {r.key: r for r in await data.fetch_treasury(client)}
    assert results["t3m@treasury"].ok and results["y10@treasury"].ok
    assert any(str(year - 1) in d and "unavailable" in d and "404" in d for d in results["t3m@treasury"].details)


def _treasury_xml(*rows: tuple[str, float, float, float]) -> str:
    """Atom/OData shape of Treasury's XML feed (Dec 2026): (date, 3M, 2Y, 10Y) per entry."""
    entries = "".join(
        f"""<entry><id>x</id><title type="text"></title><content type="application/xml"><m:properties>
        <d:Id m:type="Edm.Int32">{i}</d:Id>
        <d:NEW_DATE m:type="Edm.DateTime">{d}T00:00:00</d:NEW_DATE>
        <d:BC_1MONTH m:type="Edm.Double">9.99</d:BC_1MONTH>
        <d:BC_3MONTH m:type="Edm.Double">{m3}</d:BC_3MONTH>
        <d:BC_2YEAR m:type="Edm.Double">{y2}</d:BC_2YEAR>
        <d:BC_10YEAR m:type="Edm.Double">{y10}</d:BC_10YEAR>
        <d:BC_30YEARDISPLAY m:type="Edm.Double">9.99</d:BC_30YEARDISPLAY>
        </m:properties></content></entry>"""
        for i, (d, m3, y2, y10) in enumerate(rows)
    )
    return (
        '<?xml version="1.0" encoding="utf-8" standalone="yes"?>'
        '<feed xml:base="https://home.treasury.gov/" xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:d="http://schemas.microsoft.com/ado/2007/08/dataservices" '
        'xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata">'
        f"<title>DailyTreasuryYieldCurveRateData</title>{entries}</feed>"
    )


def test_treasury_xml_reads_the_same_record_as_the_csv() -> None:
    xml = _treasury_xml(
        ("2026-10-09", 4.25, 4.80, 5.24), ("2026-10-08", 4.23, 4.75, 5.22), ("2026-10-07", 4.22, 4.77, 5.28)
    )
    from_xml = data.parse_treasury_frames([data.parse_treasury_xml(xml)])
    from_csv = parse_treasury_csv([TREASURY_CSV])
    for key in ("t3m@treasury", "y2@treasury", "y10@treasury"):
        pd.testing.assert_series_equal(from_xml[key], from_csv[key])


def test_treasury_xml_month_with_no_sessions_is_empty_not_an_error() -> None:
    assert data.parse_treasury_xml(_treasury_xml()).empty
    with pytest.raises(data.DataError):
        data.parse_treasury_xml("<html>Not Found</html>")


@respx.mock
async def test_treasury_csv_down_falls_back_to_xml(monkeypatch) -> None:
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    now = data.datetime.now(data.timezone.utc)
    months: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if "/pages/xml" not in request.url.path:
            return httpx.Response(404)
        ym = request.url.params["field_tdr_date_value_month"]
        months.append(ym)
        return httpx.Response(200, text=_treasury_xml((f"{ym[:4]}-{ym[4:]}-15", 4.3, 4.7, 4.9)))

    respx.get(url__startswith="https://home.treasury.gov/").mock(side_effect=answer)
    async with httpx.AsyncClient() as client:
        results = {r.key: r for r in await data.fetch_treasury(client)}
    t3m = results["t3m@treasury"]
    assert t3m.ok and t3m.source == "treasury"  # same record, so still official
    assert len(t3m.series) == 12 + now.month  # every month of last year and this year so far
    assert len(months) == 12 + now.month and f"{now.year}{now.month + 1:02d}" not in months
    assert any("XML feed" in d for d in t3m.details)


@respx.mock
async def test_treasury_refusing_everything_stops_early(monkeypatch) -> None:
    """Dec 1, 2026 evening: every request 404'd. A refused run must not fire ~80 requests."""
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    route = respx.get(url__startswith="https://home.treasury.gov/").mock(return_value=httpx.Response(404))
    async with httpx.AsyncClient() as client:
        results = await data.fetch_treasury(client)
    assert not any(r.ok for r in results)
    # this year's CSV and its newest XML month, each with its retries; nothing for last year
    assert len(route.calls) == 2 * data.HTTP_ATTEMPTS
    assert "not requested" in results[0].error


@respx.mock
async def test_treasury_requests_carry_browser_headers() -> None:
    """Dec 1, 2026: Treasury answered 404 to every request from GitHub's runners with our UA."""
    route = respx.get(url__startswith="https://home.treasury.gov/").mock(
        return_value=httpx.Response(200, text=TREASURY_CSV)
    )
    async with httpx.AsyncClient(headers={"User-Agent": "regime-engine/0.3"}) as client:
        await data.fetch_treasury(client)
    assert route.calls and all("Chrome/" in c.request.headers["User-Agent"] for c in route.calls)


@respx.mock
async def test_treasury_xml_year_with_a_missing_month_fails_whole(monkeypatch) -> None:
    """A dropped month would read as a bond-market holiday downstream, so the year fails instead."""
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    year = data.datetime.now(data.timezone.utc).year

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/pages/xml" in path:
            ym = request.url.params["field_tdr_date_value_month"]
            if ym == f"{year - 1}06":
                return httpx.Response(500)
            return httpx.Response(200, text=_treasury_xml((f"{ym[:4]}-{ym[4:]}-15", 4.3, 4.7, 4.9)))
        if f"/{year - 1}/" in path:
            return httpx.Response(404)
        return httpx.Response(200, text=TREASURY_CSV)

    respx.get(url__startswith="https://home.treasury.gov/").mock(side_effect=answer)
    async with httpx.AsyncClient() as client:
        t3m = {r.key: r for r in await data.fetch_treasury(client)}["t3m@treasury"]
    assert t3m.ok and len(t3m.series) == 3  # this year's CSV only; no partial 2025
    assert any(f"{year - 1} unavailable" in d for d in t3m.details)


@respx.mock
async def test_treasury_transient_404_is_retried(monkeypatch) -> None:
    monkeypatch.setattr(data, "HTTP_BACKOFF_SECONDS", (0.0,))
    calls: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404) if calls.count(request.url.path) == 1 else httpx.Response(200, text=TREASURY_CSV)

    respx.get(url__startswith="https://home.treasury.gov/").mock(side_effect=answer)
    async with httpx.AsyncClient() as client:
        results = await data.fetch_treasury(client)
    assert all(r.ok for r in results if r.key in ("t3m@treasury", "y10@treasury"))
    assert not any(r.details for r in results)


def test_unfinished_us_session_bar_is_dropped() -> None:
    """Manual run at 09:50 ET: Alpaca's bar for today is partial and must not count as a close."""
    from datetime import datetime

    from app.data import NY, drop_unfinished_us_session

    idx = pd.to_datetime(["2026-10-13", "2026-10-14"])
    bars = pd.Series([100.0, 98.0], index=idx)
    morning = datetime(2026, 10, 14, 9, 50, tzinfo=NY)
    after = datetime(2026, 10, 14, 16, 25, tzinfo=NY)
    assert list(drop_unfinished_us_session(bars, morning).index) == [idx[0]]
    assert len(drop_unfinished_us_session(bars, after)) == 2


def test_cboe_history_highs() -> None:
    from app.data import parse_cboe_highs

    payload = {
        "data": [
            {"date": "2026-10-13", "high": "52.36", "close": "52.17"},
            {"date": "2026-10-14", "high": "53.29", "close": "51.90"},
        ]
    }
    highs = parse_cboe_highs(payload, 10.0)
    assert highs.iloc[-1] == pytest.approx(5.329)


def test_treasury_csv_reads_the_two_year() -> None:
    text = 'Date,"3 Mo","2 Yr","10 Yr"\n08/28/2026,4.20,4.34,4.80\n08/27/2026,4.20,4.20,4.78\n'
    parsed = data.parse_treasury_csv([text])
    assert parsed["y2@treasury"].diff().iloc[-1] * 100 == pytest.approx(14.0)


def test_treasury_csv_without_two_year_still_reads_ten_year() -> None:
    parsed = data.parse_treasury_csv(['Date,"3 Mo","10 Yr"\n08/28/2026,4.20,4.80\n'])
    assert "y10@treasury" in parsed and "y2@treasury" not in parsed


SPLITS_PAGE = {
    "corporate_actions": {
        "forward_splits": [
            {"symbol": "SOXX", "new_rate": 3, "old_rate": 1, "ex_date": "2026-11-05", "process_date": "2026-11-05"}
        ],
        "reverse_splits": [{"symbol": "IGV", "new_rate": 1, "old_rate": 10, "ex_date": "2026-10-20"}],
    },
    "next_page_token": None,
}
BARS_PAGE = {
    "bars": {"SOXX": [{"t": "2026-11-04T05:00:00Z", "c": 150.1}], "IGV": [{"t": "2026-11-04T05:00:00Z", "c": 98.2}]},
    "next_page_token": None,
}


def test_parse_alpaca_splits_forward_and_reverse() -> None:
    splits = data.parse_alpaca_splits([SPLITS_PAGE])
    assert splits["SOXX"][0].factor == 3.0 and str(splits["SOXX"][0].ex_date.date()) == "2026-11-05"
    assert splits["IGV"][0].factor == pytest.approx(0.1)


def test_parse_alpaca_splits_rejects_incomplete_rows() -> None:
    with pytest.raises(DataError):
        data.parse_alpaca_splits([{"corporate_actions": {"forward_splits": [{"symbol": "SOXX", "new_rate": 3}]}}])
    with pytest.raises(DataError):
        data.parse_alpaca_splits([{"message": "forbidden"}])


@respx.mock
async def test_alpaca_attaches_splits_falling_back_to_v1beta1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setattr(data, "CYCLE_PRICE_TICKERS", ())
    monkeypatch.setattr(data, "TALLY_TICKERS", {})
    respx.get(url__startswith="https://data.alpaca.markets/v2/stocks/bars").mock(
        return_value=httpx.Response(200, json=BARS_PAGE)
    )
    respx.get(url__startswith="https://data.alpaca.markets/v1/corporate-actions").mock(return_value=httpx.Response(404))
    respx.get(url__startswith="https://data.alpaca.markets/v1beta1/corporate-actions").mock(
        return_value=httpx.Response(200, json=SPLITS_PAGE)
    )
    async with httpx.AsyncClient() as client:
        results = {r.key: r for r in await data.fetch_alpaca(client)}
    soxx = results["soxx@alpaca"]
    assert soxx.ok and soxx.splits_error is None and [s.factor for s in soxx.splits] == [3.0]


@respx.mock
async def test_alpaca_split_lookup_failure_keeps_the_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setattr(data, "CYCLE_PRICE_TICKERS", ())
    monkeypatch.setattr(data, "TALLY_TICKERS", {})
    respx.get(url__startswith="https://data.alpaca.markets/v2/stocks/bars").mock(
        return_value=httpx.Response(200, json=BARS_PAGE)
    )
    respx.get(url__regex=r"https://data\.alpaca\.markets/v1(beta1)?/corporate-actions").mock(
        return_value=httpx.Response(403)
    )
    async with httpx.AsyncClient() as client:
        results = {r.key: r for r in await data.fetch_alpaca(client)}
    soxx = results["soxx@alpaca"]
    assert soxx.ok and soxx.splits == [] and "403" in (soxx.splits_error or "")


@respx.mock
async def test_cboe_history_403_falls_back_to_daily_csv() -> None:
    """Nov 20, 2026: charts/historical answered 403 for every index; the CSV and quote still answered."""
    from app.data import fetch_cboe_index, fetch_cboe_tally

    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/historical/_.*\.json").mock(return_value=httpx.Response(403))
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*TNX_History\.csv").mock(
        return_value=httpx.Response(200, text="DATE,TNX\n10/09/2026,52.400000\n10/10/2026,52.300000\n")
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*TYX_History\.csv").mock(
        return_value=httpx.Response(200, text="DATE,TYX\n10/09/2026,55.000000\n")
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/quotes/_TNX\.json").mock(
        return_value=httpx.Response(200, json=TNX_QUOTE)
    )
    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*/quotes/_TYX\.json").mock(
        return_value=httpx.Response(200, json={"data": {"close": 55.5, "last_trade_time": "2026-10-13T13:59:55-05:00"}})
    )
    async with httpx.AsyncClient() as client:
        tnx = await fetch_cboe_index(client, "y10@cboe")
        tally = {r.key: r for r in await fetch_cboe_tally(client)}
    assert tnx.ok and tnx.series is not None
    assert list(tnx.series) == pytest.approx([5.24, 5.23, 5.217])  # CSV closes + the quote's official close
    assert any("TNX_History.csv" in d for d in tnx.details)
    y30 = tally["y30@cboe"]
    assert y30.ok and y30.series is not None and y30.series.iloc[-1] == pytest.approx(5.55)
    for key in ("y10_high@cboe", "y30_high@cboe"):
        assert not tally[key].ok and "closes only" in (tally[key].error or ""), key


@respx.mock
async def test_cboe_history_and_csv_both_down_names_both() -> None:
    from app.data import fetch_cboe_index

    respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*").mock(return_value=httpx.Response(403))
    async with httpx.AsyncClient() as client:
        tnx = await fetch_cboe_index(client, "y10@cboe")
    assert not tnx.ok and "history:" in (tnx.error or "") and "TNX_History.csv" in (tnx.error or "")


@respx.mock
async def test_cboe_calls_carry_the_cboe_headers() -> None:
    from app.config import CBOE_HEADERS
    from app.data import fetch_cboe_index

    route = respx.get(url__regex=r"https://cdn-api\.cboe\.com/.*").mock(return_value=httpx.Response(403))
    async with httpx.AsyncClient(headers={"User-Agent": "other"}) as client:
        await fetch_cboe_index(client, "vix@cboe")
    assert route.calls and all(c.request.headers["User-Agent"] == CBOE_HEADERS["User-Agent"] for c in route.calls)
    assert all(c.request.headers["Referer"] == "https://www.cboe.com/" for c in route.calls)
