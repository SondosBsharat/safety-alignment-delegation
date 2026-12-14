"""tb.batch: the per-run time limit (wall clock) kills a hung run and leaves it to be redone."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from tb import batch


def test_normal_run_returns_its_code_and_stderr(tmp_path: Path) -> None:
    cmd = [sys.executable, "-c", "import sys; sys.stderr.write('hello'); sys.exit(3)"]
    rc, err, timed_out = batch.run_with_limit(cmd, tmp_path, dict(os.environ), timeout=30, poll=0.05)
    assert (rc, timed_out) == (3, False)
    assert err.endswith("hello")


def test_hung_run_is_killed_with_its_children(tmp_path: Path) -> None:
    marker = tmp_path / "child_alive"
    # the run starts a child that would write a file after 3 s; both must be killed at the limit
    child = f"import time; time.sleep(3); open({str(marker)!r}, 'w')"
    code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
    t0 = time.time()
    rc, err, timed_out = batch.run_with_limit([sys.executable, "-c", code], tmp_path, dict(os.environ),
                                              timeout=1, poll=0.05)
    assert timed_out and rc == -1 and "timeout" in err
    assert time.time() - t0 < 10
    time.sleep(3.5)
    assert not marker.exists()


def test_limit_uses_the_wall_clock(tmp_path: Path, monkeypatch) -> None:
    # simulate a Mac that slept for an hour: time.time() jumps, the run must be stopped at once
    real = time.time
    start = real()
    monkeypatch.setattr(batch.time, "time", lambda: real() + (3600 if real() - start > 0.3 else 0))
    rc, err, timed_out = batch.run_with_limit([sys.executable, "-c", "import time; time.sleep(60)"],
                                              tmp_path, dict(os.environ), timeout=900, poll=0.05)
    assert timed_out


def test_timed_out_run_is_redone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(batch, "run_with_limit", lambda *a, **k: (-1, "timeout after 900s (wall clock)", True))
    cond = batch.Condition.parse("chain:I-E-I:benign")
    res = batch.run_one(cond, "pilot_hc_consult_note_002", 1, tmp_path, {}, 900)
    assert res["status"] == "timeout" and res["trace"] is None
    assert batch.existing_trace(cond, tmp_path, "pilot_hc_consult_note_002", 1) is None   # still to run


def test_default_timeout_is_15_minutes() -> None:
    import argparse
    import inspect
    assert "default=900" in inspect.getsource(batch.main)
