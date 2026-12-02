"""Async data layer: the record first, independent checks second.

Every request goes through httpx with retries. Each source is fetched and parsed on its own;
one failing source never takes down another. Results are keyed "<input>@<source>" (see
config.INPUTS); verify.py decides what is trustworthy.

Same-day sources, so the close read is not a session behind:
  Cboe (10Y TNX, 3M IRX, VIX: history or daily CSV + delayed quote whose close is official
  after the session) · Alpaca consolidated tape (SOXX, IGV) · NY Fed (EFFR) · EODHD (KOSPI and
  Samsung end-of-day, posted 2-3h after the Korean close)
Lagging cross-checks: U.S. Treasury par curve, KRX Open API.
Same-day cross-check: Yahoo.
"""

from __future__ import annotations

import asyncio
import io
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from app.config import (
    AI_LEVERAGE_TICKERS,
    ALPACA_BARS_URL,
    ALPACA_CORPORATE_ACTIONS_URLS,
    ALPACA_SIP_MIN_AGE_MINUTES,
    CBOE_CSV_URL,
    CBOE_HEADERS,
    CBOE_HISTORY_URL,
    CBOE_INDEXES,
    CBOE_QUOTE_URL,
    CBOE_TALLY,
    CHIP_PRICE_CHECK_SYMBOLS,
    CYCLE_PRICE_TICKERS,
    EODHD_EOD_SYMBOLS,
    EODHD_EOD_URL,
    EODHD_HISTORY_DAYS,
    HISTORY_YEARS,
    HTTP_ATTEMPTS,
    HTTP_BACKOFF_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    KRX_BASE_URL,
    KRX_HISTORY_SESSIONS,
    KRX_MAX_CALLS_PER_RUN,
    NYFED_EFFR_URL,
    SECRET_ENV_VARS,
    SPLIT_LOOKAHEAD_DAYS,
    SPLIT_LOOKBACK_DAYS,
    TALLY_TICKERS,
    TREASURY_CSV_URL,
    TREASURY_HEADERS,
    TREASURY_XML_CONCURRENCY,
    TREASURY_XML_URL,
    US_SESSION_DONE_NY,
    USER_AGENT,
    YAHOO_HOSTS,
    YAHOO_SYMBOLS,
)

NY = ZoneInfo("America/New_York")
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
TREASURY_RETRY_STATUS = RETRY_STATUS | {404}  # home.treasury.gov 404s transiently (Dec 1, 2026)
KrxCache = dict[str, dict[str, float | None]]  # input -> {YYYYMMDD: close or None (no session)}


class DataError(Exception):
    pass


@dataclass(frozen=True)
class Split:
    """A share split. `factor` = new shares per old share (3.0 for 3-for-1, 0.1 for 1-for-10).

    A split-adjusted price before `ex_date` is the raw price divided by `factor`.
    """

    symbol: str
    ex_date: pd.Timestamp
    factor: float


@dataclass
class FetchResult:
    key: str  # "<input>@<source>"
    symbol: str
    source: str
    series: pd.Series | None
    error: str | None = None
    details: list[str] = field(default_factory=list)
    splits: list[Split] = field(default_factory=list)  # Alpaca only: this symbol's recent splits
    splits_error: str | None = None  # the split lookup failed (None = looked up, or not applicable)

    @property
    def ok(self) -> bool:
        return self.series is not None and not self.series.empty

    @property
    def last_date(self) -> str | None:
        if not self.ok or self.series is None:
            return None
        return str(self.series.index[-1].date())


def _clean(series: pd.Series) -> pd.Series:
    series = series.dropna()
    series.index = pd.DatetimeIndex(series.index).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if series.empty:
        raise DataError("series empty after cleaning")
    return series.astype(float)


def redact(text: str) -> str:
    """Strip secret values from anything that may be published (errors include URLs)."""
    for var in SECRET_ENV_VARS:
        value = os.environ.get(var)
        if value and len(value) >= 6:
            text = text.replace(value, "***")
    return text


def _error(exc: Exception) -> str:
    return redact(f"{type(exc).__name__}: {exc}")


def bill_bond_equivalent(discount_pct: float, days: int = 91) -> float:
    """13-week bill: discount rate -> bond-equivalent yield (the basis Treasury's curve uses).

    BEY = 365 * d / (360 - days * d), with d as a decimal.
    """
    d = discount_pct / 100.0
    return 100.0 * 365.0 * d / (360.0 - days * d)


async def get_with_retry(
    client: httpx.AsyncClient, url: str, *, retry_status: frozenset[int] | set[int] = RETRY_STATUS, **kwargs: Any
) -> httpx.Response:
    """GET with retries on 429/5xx/transport errors (or `retry_status`). Raises the last error."""
    last_exc: Exception | None = None
    for attempt in range(HTTP_ATTEMPTS):
        try:
            response = await client.get(url, **kwargs)
            if response.status_code not in retry_status:
                response.raise_for_status()
                return response
            last_exc = httpx.HTTPStatusError(
                f"HTTP {response.status_code}", request=response.request, response=response
            )
        except httpx.TransportError as exc:
            last_exc = exc
        if attempt < HTTP_ATTEMPTS - 1:
            await asyncio.sleep(HTTP_BACKOFF_SECONDS[min(attempt, len(HTTP_BACKOFF_SECONDS) - 1)])
    assert last_exc is not None
    raise last_exc


# --- Parsers (pure) -------------------------------------------------------------------


def parse_yahoo_chart(payload: dict[str, Any]) -> tuple[pd.Series, bool]:
    """Daily closes by exchange-local date, plus whether the live quote was appended."""
    chart = payload.get("chart") or {}
    results = chart.get("result")
    if not results:
        raise DataError(f"Yahoo returned no result: {chart.get('error')}")
    result = results[0]
    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    closes = ((result.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    if not timestamps or len(timestamps) != len(closes):
        raise DataError("Yahoo payload missing timestamps/closes")
    gmtoffset = int(meta.get("gmtoffset") or 0)
    index = pd.to_datetime(np.asarray(timestamps, dtype="int64") + gmtoffset, unit="s")
    values = pd.to_numeric(pd.Series(closes, dtype="object"), errors="coerce").to_numpy(dtype=float)
    series = _clean(pd.Series(values, index=index))

    appended = False
    price, when = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if isinstance(price, (int, float)) and isinstance(when, (int, float)) and price > 0:
        quote_day = pd.to_datetime(int(when) + gmtoffset, unit="s").normalize()
        if quote_day > series.index[-1]:
            series = pd.concat([series, pd.Series([float(price)], index=[quote_day])])
            appended = True
    return series, appended


def parse_cboe_history(payload: dict[str, Any], scale: float) -> pd.Series:
    rows = payload.get("data") or []
    if not rows:
        raise DataError("Cboe history returned no rows")
    index = pd.to_datetime([r["date"] for r in rows])
    values = pd.to_numeric(pd.Series([r.get("close") for r in rows], dtype="object"), errors="coerce")
    return _clean(pd.Series(values.to_numpy(dtype=float) / scale, index=index))


def parse_cboe_highs(payload: dict[str, Any], scale: float) -> pd.Series:
    """Each session's intraday high from Cboe's daily history."""
    rows = payload.get("data") or []
    if not rows:
        raise DataError("Cboe history returned no rows")
    index = pd.to_datetime([r["date"] for r in rows])
    values = pd.to_numeric(pd.Series([r.get("high") for r in rows], dtype="object"), errors="coerce")
    return _clean(pd.Series(values.to_numpy(dtype=float) / scale, index=index))


def parse_cboe_quote(payload: dict[str, Any], scale: float, cutoff_ny: str) -> tuple[pd.Timestamp, float] | None:
    """The quote's close, dated in New York, once the session is over; otherwise None.

    `last_trade_time` comes with an offset (rates, Central time) or without one (VIX, which
    Cboe stamps in New York time). A quote before `cutoff_ny` is intraday or an overnight
    print and is never treated as a close.
    """
    data = payload.get("data") or {}
    raw_time, close = data.get("last_trade_time"), data.get("close")
    if not raw_time or not isinstance(close, (int, float)) or close <= 0:
        return None
    stamp = pd.Timestamp(raw_time)
    stamp = stamp.tz_localize(NY) if stamp.tzinfo is None else stamp.tz_convert(NY)
    hour, minute = (int(x) for x in cutoff_ny.split(":"))
    if (stamp.hour, stamp.minute) < (hour, minute):
        return None
    return pd.Timestamp(stamp.date()), float(close) / scale


def parse_eodhd_eod(rows: list[dict[str, Any]]) -> pd.Series:
    if not isinstance(rows, list) or not rows:
        raise DataError("EODHD returned no rows")
    index = pd.to_datetime([r["date"] for r in rows])
    values = pd.to_numeric(pd.Series([r.get("close") for r in rows], dtype="object"), errors="coerce")
    return _clean(pd.Series(values.to_numpy(dtype=float), index=index))


# Treasury par curve columns read. The 6M and 1Y (Nov 2026) give the rate-cut catalyst its
# market-implied path between the 3M bill and the 2Y; like the 2Y they are official, not cross-checked.
TREASURY_COLUMNS = (
    ("y10@treasury", "10 Yr"),
    ("t3m@treasury", "3 Mo"),
    ("y6m@treasury", "6 Mo"),
    ("y1@treasury", "1 Yr"),
    ("y2@treasury", "2 Yr"),
)


def parse_treasury_csv(texts: list[str]) -> dict[str, pd.Series]:
    return parse_treasury_frames([pd.read_csv(io.StringIO(t)) for t in texts if t.strip()])


# XML feed property -> the CSV column it carries (same record, same values).
TREASURY_XML_FIELDS = {
    "NEW_DATE": "Date",
    "BC_3MONTH": "3 Mo",
    "BC_6MONTH": "6 Mo",
    "BC_1YEAR": "1 Yr",
    "BC_2YEAR": "2 Yr",
    "BC_10YEAR": "10 Yr",
}


def parse_treasury_xml(text: str) -> pd.DataFrame:
    """One month of Treasury's XML feed as a frame shaped like the CSV ("Date" as MM/DD/YYYY).

    A month with no sessions yet (the 1st, before the evening post) is an empty frame, not an error.
    """
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise DataError(f"Treasury XML did not parse: {exc}") from exc
    if root.tag.rsplit("}", 1)[-1] != "feed":
        raise DataError(f"Treasury XML root is {root.tag!r}, not an Atom feed")
    rows = []
    for props in root.iter():
        if props.tag.rsplit("}", 1)[-1] != "properties":
            continue
        row: dict[str, str | None] = {}
        for child in props:
            name = child.tag.rsplit("}", 1)[-1]
            if name in TREASURY_XML_FIELDS:
                row[TREASURY_XML_FIELDS[name]] = (child.text or "").strip() or None
        if not row.get("Date"):
            raise DataError("Treasury XML entry without NEW_DATE")
        row["Date"] = pd.Timestamp(str(row["Date"])[:10]).strftime("%m/%d/%Y")
        rows.append(row)
    present = [c for c in TREASURY_XML_FIELDS.values() if any(c in r for r in rows)]
    return pd.DataFrame(rows, columns=present or ["Date"])


def parse_treasury_frames(frames: list[pd.DataFrame]) -> dict[str, pd.Series]:
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise DataError("Treasury returned no rows")
    frame = pd.concat(frames, ignore_index=True)
    for column in ("Date", "10 Yr", "3 Mo"):
        if column not in frame.columns:
            raise DataError(f"Treasury CSV missing column {column!r}")
    index = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
    out = {}
    for key, column in TREASURY_COLUMNS:
        if column not in frame.columns:  # 6M/1Y/2Y are extras; their absence must not break the 10Y/3M
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if column not in ("10 Yr", "3 Mo") and np.isnan(values).all():
            continue  # an extra with no values is absent, not a reason to drop the 10Y/3M
        out[key] = _clean(pd.Series(values, index=index))
    return out


def parse_cboe_csv(text: str, symbol: str, scale: float = 1.0) -> pd.Series:
    """Cboe's daily-prices CSV: DATE,OPEN,HIGH,LOW,CLOSE (VIX) or DATE,<SYMBOL> (TNX, TYX, IRX)."""
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    column = "CLOSE" if "CLOSE" in frame.columns else symbol.upper()
    if "DATE" not in frame.columns or column not in frame.columns:
        raise DataError(f"Cboe CSV missing DATE/{column}")
    index = pd.to_datetime(frame["DATE"], format="%m/%d/%Y")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return _clean(pd.Series(values / scale, index=index))


def parse_nyfed_effr(payload: dict[str, Any]) -> pd.Series:
    rows = [r for r in payload.get("refRates") or [] if r.get("type") == "EFFR"]
    if not rows:
        raise DataError("NY Fed returned no EFFR rows")
    rows.sort(key=lambda r: r["effectiveDate"])
    latest = rows[-1]
    low, high = latest.get("targetRateFrom"), latest.get("targetRateTo")
    rate = float(latest["percentRate"])
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and not low - 0.25 <= rate <= high + 0.25:
        raise DataError(f"EFFR {rate} is inconsistent with the target range {low}-{high}")
    index = pd.to_datetime([r["effectiveDate"] for r in rows])
    return _clean(pd.Series([float(r["percentRate"]) for r in rows], index=index))


def parse_alpaca_bars(pages: list[dict[str, Any]], symbol: str) -> pd.Series:
    bars = [bar for page in pages for bar in ((page.get("bars") or {}).get(symbol) or [])]
    if not bars:
        raise DataError(f"Alpaca returned no bars for {symbol}")
    stamps = pd.to_datetime([b["t"] for b in bars], utc=True).tz_convert("America/New_York").tz_localize(None)
    return _clean(pd.Series([float(b["c"]) for b in bars], index=stamps))


def parse_alpaca_splits(pages: list[dict[str, Any]]) -> dict[str, list[Split]]:
    """Forward and reverse splits from Alpaca's corporate-actions API, by symbol."""
    out: dict[str, list[Split]] = {}
    for page in pages:
        actions = page.get("corporate_actions")
        if not isinstance(actions, dict):
            raise DataError("Alpaca corporate actions: no corporate_actions object")
        for kind in ("forward_splits", "reverse_splits"):
            for row in actions.get(kind) or []:
                symbol, ex_date = row.get("symbol"), row.get("ex_date")
                new_rate, old_rate = row.get("new_rate"), row.get("old_rate")
                if not symbol or not ex_date or not new_rate or not old_rate:
                    raise DataError(f"Alpaca {kind} row incomplete: {sorted(row)}")
                factor = float(new_rate) / float(old_rate)
                if factor <= 0 or factor == 1.0:
                    raise DataError(f"Alpaca {kind} row has rate {new_rate}:{old_rate}")
                out.setdefault(str(symbol), []).append(Split(str(symbol), pd.Timestamp(str(ex_date)), factor))
    for splits in out.values():
        splits.sort(key=lambda s: s.ex_date)
    return out


def _krx_number(text: Any) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except ValueError:
        return None


def parse_krx_kospi(payload: dict[str, Any]) -> float | None:
    for row in payload.get("OutBlock_1") or []:
        if str(row.get("IDX_NM", "")).strip() == "코스피":
            return _krx_number(row.get("CLSPRC_IDX"))
    return None


def parse_krx_samsung(payload: dict[str, Any]) -> float | None:
    for row in payload.get("OutBlock_1") or []:
        code = str(row.get("ISU_CD", "")).strip()
        if code == "005930" or (code.startswith("KR7") and code[3:9] == "005930"):
            return _krx_number(row.get("TDD_CLSPRC"))
    return None


# --- Fetchers -------------------------------------------------------------------------


async def fetch_yahoo(client: httpx.AsyncClient, key: str, symbol: str) -> FetchResult:
    errors: list[str] = []
    for number, host in enumerate(YAHOO_HOSTS, start=1):
        url = f"https://{host}/v8/finance/chart/{quote(symbol, safe='')}"
        try:
            response = await get_with_retry(client, url, params={"range": f"{HISTORY_YEARS}y", "interval": "1d"})
            series, appended = parse_yahoo_chart(response.json())
            if key == "y10@yahoo" and float(series.median()) > 25.0:
                series = series / 10.0  # older ^TNX convention: yield x10
            details = ["live quote appended"] if appended else []
            if number > 1:
                details.append(f"backup host {host}")
            return FetchResult(key, symbol, "yahoo", series, details=details)
        except Exception as exc:
            errors.append(f"{host}: {_error(exc)}")
    return FetchResult(key, symbol, "yahoo", None, "; ".join(errors))


def _refused(exc: BaseException) -> bool:
    """403/404 after retries: the host turning us away, not a passing fault."""
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (403, 404)


async def _treasury_year_xml(client: httpx.AsyncClient, year: int, now: datetime) -> pd.DataFrame:
    """A whole year from the XML feed, month by month. Every month must answer or the year fails:
    a missing month would read downstream as a bond-market holiday (no 2Y move), not a gap.

    The newest month goes first, alone: if it fails, the other months are not requested.
    """
    last_month = now.month if year == now.year else 12
    semaphore = asyncio.Semaphore(TREASURY_XML_CONCURRENCY)

    async def month(m: int) -> pd.DataFrame:
        params = {"data": "daily_treasury_yield_curve", "field_tdr_date_value_month": f"{year}{m:02d}"}
        async with semaphore:
            response = await get_with_retry(
                client, TREASURY_XML_URL, params=params, headers=TREASURY_HEADERS, retry_status=TREASURY_RETRY_STATUS
            )
        return parse_treasury_xml(response.text)

    newest = await month(last_month)
    rest = await asyncio.gather(*(month(m) for m in range(1, last_month)))
    return pd.concat([*rest, newest], ignore_index=True)


async def fetch_treasury(client: httpx.AsyncClient) -> list[FetchResult]:
    """Treasury par curve, one calendar year at a time (newest first), each year on its own: the
    CSV, else the same record from the XML feed.

    Dec 1, 2026 (16:40): the 2025 CSV answered 404 and, because the years were all-or-nothing, the
    2026 file was thrown away with it: the 3M bill, whose only record is Treasury, went unavailable
    along with the 2Y/6M/1Y. Now a failed CSV year falls back to the XML feed; a year neither path
    serves is noted and the others still count (verify.py's stale-date check catches a run left with
    only an old year). Treasury's 404s are retried like a 5xx.
    The same evening every request from GitHub's runners answered 404 (a refusal, not a fault). When
    a year's CSV and XML are both refused, the remaining years are not requested: a refused run makes
    a handful of requests instead of ~80, which would only prolong a rate-based block.
    """
    now = datetime.now(timezone.utc)
    frames: list[pd.DataFrame] = []
    details: list[str] = []
    failed: list[str] = []
    refused = False
    for y in range(now.year, now.year - HISTORY_YEARS, -1):
        if refused:
            failed.append(f"{y}: not requested (Treasury refused every request this run)")
            continue
        params = {"type": "daily_treasury_yield_curve", "field_tdr_date_value": str(y), "_format": "csv"}
        try:
            response = await get_with_retry(
                client,
                TREASURY_CSV_URL.format(year=y),
                params=params,
                headers=TREASURY_HEADERS,
                retry_status=TREASURY_RETRY_STATUS,
            )
            if response.text.strip():
                frame = pd.read_csv(io.StringIO(response.text))
                if not {"Date", "3 Mo", "10 Yr"} <= set(frame.columns):  # an error page served as 200
                    raise DataError(f"CSV has no par-curve columns ({list(frame.columns)[:3]})")
                frames.append(frame)
            continue
        except Exception as exc:
            csv_exc: Exception = exc
        try:
            frames.append(await _treasury_year_xml(client, y, now))
            details.append(f"{y} from Treasury's XML feed (CSV: {_error(csv_exc)})")
        except Exception as xml_exc:
            failed.append(f"{y}: CSV: {_error(csv_exc)}; XML: {_error(xml_exc)}")
            refused = _refused(csv_exc) and _refused(xml_exc)
    try:
        parsed = parse_treasury_frames(frames)
    except Exception as exc:
        reason = "; ".join(failed) if failed else _error(exc)
        return [FetchResult(k, k.split("@")[0].upper(), "treasury", None, reason) for k, _ in TREASURY_COLUMNS]
    details += [f"{f.split(':')[0]} unavailable ({f.split(': ', 1)[1]})" for f in failed]
    return [FetchResult(k, k.split("@")[0].upper(), "treasury", s, details=list(details)) for k, s in parsed.items()]


async def _cboe_daily(
    client: httpx.AsyncClient, symbol: str, scale: float
) -> tuple[pd.Series, pd.Series | None, list[str]]:
    """Daily closes (and highs when available): history endpoint first, then the daily-prices CSV.

    Raises only if both fail. Highs are None when the closes came from the CSV (closes only).
    """
    try:
        payload = (await get_with_retry(client, CBOE_HISTORY_URL.format(symbol=symbol), headers=CBOE_HEADERS)).json()
        closes = parse_cboe_history(payload, scale)
    except Exception as history_exc:
        try:
            text = (await get_with_retry(client, CBOE_CSV_URL.format(symbol=symbol), headers=CBOE_HEADERS)).text
            closes = parse_cboe_csv(text, symbol, scale)
        except Exception as csv_exc:
            raise DataError(f"history: {_error(history_exc)}; {symbol}_History.csv: {_error(csv_exc)}") from csv_exc
        return closes, None, [f"history from {symbol}_History.csv (history endpoint: {_error(history_exc)})"]
    try:  # good closes stand even if the highs don't parse
        return closes, parse_cboe_highs(payload, scale), []
    except Exception as exc:
        return closes, None, [f"intraday highs unavailable ({_error(exc)})"]


async def _splice_quote(
    client: httpx.AsyncClient, symbol: str, scale: float, cutoff: str, history: pd.Series, details: list[str]
) -> pd.Series:
    """Put the delayed quote's official close on the history once its session is over."""
    try:
        close = parse_cboe_quote(
            (await get_with_retry(client, CBOE_QUOTE_URL.format(symbol=symbol), headers=CBOE_HEADERS)).json(),
            scale,
            cutoff,
        )
    except Exception as exc:
        details.append(f"quote unavailable ({_error(exc)})")
        return history
    if close is None:
        details.append("quote not final yet")
        return history
    day, value = close
    details.append(f"official close for {day.date()} from the delayed quote")
    history = history[history.index != day]
    spliced: pd.Series = pd.concat([history, pd.Series([value], index=[day])]).sort_index()
    return spliced


async def fetch_cboe_index(client: httpx.AsyncClient, key: str) -> FetchResult:
    symbol, scale, cutoff = CBOE_INDEXES[key]
    details: list[str] = []
    try:
        history, _, details = await _cboe_daily(client, symbol, scale)
        history = await _splice_quote(client, symbol, scale, cutoff, history, details)
        if key == "t3m@cboe":
            history = history.map(bill_bond_equivalent)
        return FetchResult(key, f"^{symbol}", "cboe", history, details=details)
    except Exception as exc:
        return FetchResult(key, f"^{symbol}", "cboe", None, _error(exc), details)


async def fetch_cboe_tally(client: httpx.AsyncClient) -> list[FetchResult]:
    """Closes and intraday highs for the tally (10Y high, 30Y close and high). Classification only."""
    out = []
    for name, (symbol, scale, cutoff) in CBOE_TALLY.items():
        close_key, high_key = f"{name}@cboe", f"{name}_high@cboe"
        try:
            closes, highs, details = await _cboe_daily(client, symbol, scale)
        except Exception as exc:
            keys = [high_key] if name == "y10" else [close_key, high_key]
            out += [FetchResult(k, f"^{symbol}", "cboe", None, _error(exc)) for k in keys]
            continue
        if name != "y10":  # the 10Y close is the y10 input itself (fetch_cboe_index)
            closes = await _splice_quote(client, symbol, scale, cutoff, closes, details)
            out.append(FetchResult(close_key, f"^{symbol}", "cboe", closes, details=list(details)))
        if highs is None:
            from_csv = any(d.startswith("history from") for d in details)
            reason = "intraday highs unavailable: " + (
                "history endpoint failed and the daily CSV has closes only" if from_csv else "; ".join(details)
            )
            out.append(FetchResult(high_key, f"^{symbol}", "cboe", None, reason, details))
        else:
            out.append(FetchResult(high_key, f"^{symbol}", "cboe", highs, details=details))
    return out


async def fetch_eodhd(client: httpx.AsyncClient) -> list[FetchResult]:
    token = os.environ.get("EODHD_API_KEY")
    keys = [*EODHD_EOD_SYMBOLS]
    if not token:
        return [FetchResult(k, k, "eodhd", None, "not configured (EODHD_API_KEY)") for k in keys]
    out: list[FetchResult] = []
    start = (datetime.now(timezone.utc) - timedelta(days=EODHD_HISTORY_DAYS)).strftime("%Y-%m-%d")
    for key, symbol in EODHD_EOD_SYMBOLS.items():
        try:
            response = await get_with_retry(
                client, EODHD_EOD_URL.format(symbol=symbol), params={"api_token": token, "fmt": "json", "from": start}
            )
            out.append(FetchResult(key, symbol, "eodhd", parse_eodhd_eod(response.json())))
        except Exception as exc:
            out.append(FetchResult(key, symbol, "eodhd", None, _error(exc)))
    return out


async def fetch_nyfed(client: httpx.AsyncClient) -> FetchResult:
    try:
        response = await get_with_retry(client, NYFED_EFFR_URL)
        return FetchResult("effr@nyfed", "EFFR", "nyfed", parse_nyfed_effr(response.json()))
    except Exception as exc:
        return FetchResult("effr@nyfed", "EFFR", "nyfed", None, _error(exc))


async def fetch_alpaca(client: httpx.AsyncClient) -> list[FetchResult]:
    targets = {"soxx@alpaca": "SOXX", "igv@alpaca": "IGV"}
    targets.update({f"{t.lower()}@alpaca": t for t in (*CYCLE_PRICE_TICKERS, *TALLY_TICKERS.values())})
    return await _fetch_alpaca_bars(client, targets)


async def fetch_alpaca_leverage(client: httpx.AsyncClient) -> list[FetchResult]:
    """The debt-funded AI names, in a request of their own: a symbol Alpaca rejects (a delisting,
    a rename) must never take SOXX and IGV down with it."""
    return await _fetch_alpaca_bars(client, {f"{t.lower()}@alpaca": t for t in AI_LEVERAGE_TICKERS})


async def _fetch_alpaca_bars(client: httpx.AsyncClient, targets: dict[str, str]) -> list[FetchResult]:
    key_id, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not key_id or not secret:
        return [
            FetchResult(k, s, "alpaca", None, "not configured (APCA_API_KEY_ID / APCA_API_SECRET_KEY)")
            for k, s in targets.items()
        ]
    now = datetime.now(timezone.utc)
    params: dict[str, str] = {
        "symbols": ",".join(targets.values()),
        "timeframe": "1Day",
        "start": (now - timedelta(days=365 * HISTORY_YEARS)).strftime("%Y-%m-%d"),
        "end": (now - timedelta(minutes=ALPACA_SIP_MIN_AGE_MINUTES)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": "sip",
        "adjustment": "split",
        "limit": "10000",
    }
    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    try:
        pages: list[dict[str, Any]] = []
        for _ in range(10):
            page = (await get_with_retry(client, ALPACA_BARS_URL, params=params, headers=headers)).json()
            pages.append(page)
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
    except Exception as exc:
        return [FetchResult(k, s, "alpaca", None, _error(exc)) for k, s in targets.items()]
    splits: dict[str, list[Split]] = {}
    splits_error: str | None = None
    try:
        splits = await fetch_alpaca_splits(client, list(targets.values()), headers, now)
    except Exception as exc:  # the bars are still good; verify says the split check couldn't run
        splits_error = _error(exc)
    out = []
    for key, symbol in targets.items():
        try:
            bars = drop_unfinished_us_session(parse_alpaca_bars(pages, symbol), now)
            out.append(
                FetchResult(key, symbol, "alpaca", bars, splits=splits.get(symbol, []), splits_error=splits_error)
            )
        except Exception as exc:
            out.append(FetchResult(key, symbol, "alpaca", None, _error(exc)))
    return out


async def fetch_alpaca_splits(
    client: httpx.AsyncClient, symbols: list[str], headers: dict[str, str], now: datetime
) -> dict[str, list[Split]]:
    """Recent and announced splits for `symbols`. Raises if no endpoint answers."""
    today = now.astimezone(NY).date()
    params: dict[str, str] = {
        "symbols": ",".join(symbols),
        "types": "forward_split,reverse_split",
        "start": (today - timedelta(days=SPLIT_LOOKBACK_DAYS)).isoformat(),
        "end": (today + timedelta(days=SPLIT_LOOKAHEAD_DAYS)).isoformat(),
        "limit": "1000",
    }
    last_exc: Exception | None = None
    for url in ALPACA_CORPORATE_ACTIONS_URLS:
        query = dict(params)
        pages: list[dict[str, Any]] = []
        try:
            for _ in range(10):
                page = (await get_with_retry(client, url, params=query, headers=headers)).json()
                pages.append(page)
                if not page.get("next_page_token"):
                    break
                query["page_token"] = page["next_page_token"]
            return parse_alpaca_splits(pages)
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code != 404:  # only a missing path moves on to the older one
                raise
    assert last_exc is not None
    raise last_exc


def drop_unfinished_us_session(series: pd.Series, now: datetime) -> pd.Series:
    """Drop today's daily bar until the US session is over.

    A run during market hours (a manual dispatch at 09:50) otherwise gets a partial bar for
    today, which Yahoo's equally partial bar then "confirms" as a finished close.
    """
    now_ny = now.astimezone(NY)
    if now_ny.strftime("%H:%M") >= US_SESSION_DONE_NY or series.empty:
        return series
    today = pd.Timestamp(now_ny.date())
    return series[series.index < today]


def krx_candidate_dates(today_kst: pd.Timestamp, sessions: int) -> list[str]:
    """Weekdays from yesterday (KST) backwards, newest first. Holidays resolve as empty."""
    days = pd.bdate_range(end=today_kst - pd.Timedelta(days=1), periods=int(sessions * 1.1) + 10)
    return [d.strftime("%Y%m%d") for d in reversed(days)]


async def fetch_krx(client: httpx.AsyncClient, cache: KrxCache) -> list[FetchResult]:
    """KOSPI and Samsung official closes. One call per date, so history is cached.

    KRX posts a session's data at 08:00 KST the next business day; dates within the last
    three days that come back empty are not cached as holidays (they may just be early).
    """
    endpoints = {
        "kospi@krx": ("idx/kospi_dd_trd", parse_krx_kospi, "KOSPI"),
        "samsung@krx": ("sto/stk_bydd_trd", parse_krx_samsung, "005930"),
    }
    api_key = os.environ.get("KRX_API_KEY")
    if not api_key:
        return [FetchResult(k, v[2], "krx", None, "not configured (KRX_API_KEY)") for k, v in endpoints.items()]

    today_kst = pd.Timestamp(datetime.now(timezone(timedelta(hours=9))).date())
    recent_cutoff = (today_kst - pd.Timedelta(days=3)).strftime("%Y%m%d")
    candidates = krx_candidate_dates(today_kst, KRX_HISTORY_SESSIONS)
    semaphore = asyncio.Semaphore(4)
    out = []
    for key, (path, parser, symbol) in endpoints.items():
        known = cache.setdefault(key, {})
        todo = [d for d in candidates if d not in known or (known[d] is None and d >= recent_cutoff)]
        todo = todo[:KRX_MAX_CALLS_PER_RUN]
        errors: list[str] = []

        async def one(
            day: str,
            path: str = path,
            parser: Any = parser,
            known: dict[str, float | None] = known,
            errors: list[str] = errors,
        ) -> None:
            async with semaphore:
                try:
                    response = await get_with_retry(
                        client, f"{KRX_BASE_URL}/{path}", params={"basDd": day}, headers={"AUTH_KEY": api_key}
                    )
                    known[day] = parser(response.json())
                except Exception as exc:
                    errors.append(f"{day}: {_error(exc)}")

        await asyncio.gather(*(one(d) for d in todo))
        values = {d: v for d, v in known.items() if v is not None}
        details = [f"{len(todo)} dates requested"] if todo else []
        if errors:
            details.append(f"{len(errors)} date requests failed")
        if not values:
            out.append(FetchResult(key, symbol, "krx", None, errors[0] if errors else "no KRX data yet", details))
            continue
        series = pd.Series(list(values.values()), index=pd.to_datetime(list(values), format="%Y%m%d"))
        out.append(FetchResult(key, symbol, "krx", _clean(series), None, details))
    return out


async def fetch_all(
    client: httpx.AsyncClient | None = None, krx_cache: KrxCache | None = None
) -> dict[str, FetchResult]:
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            timeout=HTTP_TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )
    cache: KrxCache = krx_cache if krx_cache is not None else {}
    try:
        singles = await asyncio.gather(
            fetch_nyfed(client),
            *(fetch_cboe_index(client, k) for k in CBOE_INDEXES),
            *(fetch_yahoo(client, k, s) for k, s in YAHOO_SYMBOLS.items()),
            *(fetch_yahoo(client, k, s) for k, s in CHIP_PRICE_CHECK_SYMBOLS.items()),
        )
        groups = await asyncio.gather(
            fetch_treasury(client),
            fetch_alpaca(client),
            fetch_alpaca_leverage(client),
            fetch_eodhd(client),
            fetch_krx(client, cache),
            fetch_cboe_tally(client),
        )
    finally:
        if owns_client:
            await client.aclose()
    results = [*singles, *(r for group in groups for r in group)]
    return {r.key: r for r in results}
