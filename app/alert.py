"""Post a Pheme line to Discord when a publish run is not clean, and once when it is clean again.

    python -m app.alert site/regime.json [state/pheme_state.json]

Posts when data quality is DEGRADED or STALE, or when the run produced no regime.json
or could not save it (the workflow then passes a missing path).
Posts one "back to clean" line on the first OK read after any of those (Dec 2, 2026: the channel's
last word on the Treasury outage stayed "DEGRADED" after the fix, because a clean read was silent).
Otherwise silent. The last status Pheme reported lives in pheme_state.json on the snapshots release;
without it (first run) the previous history row stands in. Same conventions as meridian-clock's pheme.py:
discord.com only, Mozilla User-Agent (urllib's default UA gets HTTP 403), never log the URL.
Unset DISCORD_PHEME_WEBHOOK: prints "Pheme silent: no webhook" and exits 0.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PAGE_URL = "https://chrisrileyy91-gif.github.io/regime-engine/"
MAX_LINES = 8


NOT_CLEAN = ("DEGRADED", "STALE", "FAILED")


def status_of(payload: dict[str, Any] | None) -> str:
    if payload is None:
        return "FAILED"
    return str((payload.get("data_quality") or {}).get("status", "OK"))


def previous_status(state_path: Path | None, history_path: Path) -> tuple[str | None, str | None]:
    """(status, since) Pheme last reported. Falls back to the history row before this run's."""
    saved = _read(state_path) if state_path else None
    if isinstance(saved, dict) and saved.get("status"):
        return str(saved["status"]), saved.get("since")
    rows = _read(history_path)
    if isinstance(rows, list) and len(rows) >= 2 and isinstance(rows[-2], dict):
        return rows[-2].get("data_quality"), rows[-2].get("as_of")
    return None, None


def recovery_message(payload: dict[str, Any], run_context: str, was: str, since: str | None) -> str:
    summary = (payload.get("data_quality") or {}).get("summary", "")
    when = f" since {since}" if since else ""
    return f"Regime read back to clean ({run_context}): {summary} Was {was}{when}.\n{PAGE_URL}"


def build_message(payload: dict[str, Any] | None, run_context: str) -> str | None:
    if payload is None:
        return f"Regime publish FAILED ({run_context}): no new read went out. The page still shows the last good read."
    quality = payload.get("data_quality") or {}
    status = quality.get("status", "OK")
    if status == "OK":
        return None
    lines = [f"Regime read {status} ({run_context}): {quality.get('summary', '')}"]
    warns = [i["message"] for i in quality.get("issues", []) if i.get("severity") == "warn"]
    lines += [f"- {m}" for m in warns[:MAX_LINES]]
    if len(warns) > MAX_LINES:
        lines.append(f"- and {len(warns) - MAX_LINES} more")
    lines.append(PAGE_URL)
    return "\n".join(lines)


def post(webhook: str, content: str) -> None:
    if not webhook.startswith("https://discord.com/"):
        raise ValueError("webhook must be a https://discord.com/ URL")
    body = json.dumps({"username": "Pheme", "content": content[:1900]}).encode()
    request = urllib.request.Request(
        webhook,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (regime-engine)"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        if response.status not in (200, 204):
            raise RuntimeError(f"Discord returned HTTP {response.status}")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    path = Path(args[0]) if args else Path("site/regime.json")
    state_path = Path(args[1]) if len(args) > 1 else None
    run_context = os.environ.get("RUN_CONTEXT", "manual run")
    payload = _read(path)
    if not isinstance(payload, dict):
        payload = None
    status = status_of(payload)
    was, since = previous_status(state_path, path.parent / "history.json")
    message = build_message(payload, run_context)
    if message is None and payload is not None and was in NOT_CLEAN:
        message = recovery_message(payload, run_context, was, since)
    if state_path is not None:  # what Pheme has now reported; `since` = when this status began
        now = datetime.now(ZoneInfo("America/New_York"))
        keep_since = since if status == was else f"{now:%b} {now.day}, {now:%I:%M %p} ET".replace(" 0", " ")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"status": status, "since": keep_since}), encoding="utf-8")
    if message is None:
        print("Pheme: read is clean, nothing to post")
        return 0
    print(message)
    webhook = os.environ.get("DISCORD_PHEME_WEBHOOK", "")
    if not webhook:
        print("Pheme silent: no webhook")
        return 0
    try:
        post(webhook, message)
    except Exception as exc:
        print(f"Pheme post failed: {type(exc).__name__}", file=sys.stderr)  # never echo the URL
        return 1
    print("Pheme: posted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
