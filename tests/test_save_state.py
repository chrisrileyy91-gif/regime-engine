"""The state save must survive GitHub API errors (Dec 31, 2026: one HTTP 500 lost two caches)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.snapshot import load_news_cache

SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "save_state.sh"

# Stands in for gh: deletes the asset, then fails while failures remain for that file.
FAKE_GH = """#!/usr/bin/env bash
file=$4; name=$(basename "$file")
rm -f "$STORE/$name"
left=$(cat "$STORE/.fail_$name" 2>/dev/null || echo 0)
if [ "$left" -gt 0 ]; then echo $((left - 1)) > "$STORE/.fail_$name"; echo "HTTP 500" >&2; exit 1; fi
cp "$file" "$STORE/$name"
"""


def _run(tmp_path: Path, failures: dict[str, int]) -> tuple[subprocess.CompletedProcess[str], Path]:
    store, bin_dir, state = tmp_path / "store", tmp_path / "bin", tmp_path / "state"
    for folder in (store, bin_dir, state):
        folder.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "gh").chmod(0o755)
    files = [state / "a.json", state / "b.json"]
    for f in files:
        f.write_text("new", encoding="utf-8")
        (store / f.name).write_text("old", encoding="utf-8")
    for name, count in failures.items():
        (store / f".fail_{name}").write_text(str(count), encoding="utf-8")
    env = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "STORE": str(store),
        "RELEASE": "snapshots",
        "SAVE_RETRY_DELAYS": "0 0",
    }
    return subprocess.run(["bash", str(SCRIPT), *map(str, files)], env=env, capture_output=True, text=True), store


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
def test_a_transient_error_is_retried_and_nothing_is_lost(tmp_path: Path) -> None:
    done, store = _run(tmp_path, {"a.json": 2})
    assert done.returncode == 0, done.stdout + done.stderr
    assert (store / "a.json").read_text() == (store / "b.json").read_text() == "new"


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
def test_a_lasting_error_fails_the_step_but_still_saves_the_other_files(tmp_path: Path) -> None:
    done, store = _run(tmp_path, {"a.json": 99})
    assert done.returncode == 1
    assert "a.json" in done.stdout and "::error::" in done.stdout
    assert (store / "b.json").read_text() == "new"


def test_a_lost_news_cache_is_rebuilt_from_the_last_snapshot(tmp_path: Path) -> None:
    label = {"category": "policy", "summary": "s", "evidence": []}
    days = [{"date": "2026-12-22", "news": label}, {"date": "2026-12-14", "news": None}]
    (tmp_path / "regime.json").write_text(json.dumps({"tally": {"days": days}}), encoding="utf-8")
    assert load_news_cache(tmp_path) == {"2026-12-22": label}
    (tmp_path / "news_cache.json").write_text("{}", encoding="utf-8")
    assert load_news_cache(tmp_path) == {}  # a file that exists always wins


def test_no_state_at_all_starts_empty(tmp_path: Path) -> None:
    assert load_news_cache(tmp_path) == {}
