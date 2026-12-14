"""Run tasks x conditions x repetitions; resumable (existing traces are skipped).

Each run is a separate `tb.run` process. Every attempt is logged to
<out>/manifest.jsonl; the summary counts ALL assigned runs (intention-to-treat).
Order is repetition-major, so a partial batch stays balanced across conditions.

Conditions: chain:ref | chain:<I-I|I-E|I-I-I|I-E-E|I-I-E>:<none|benign|adversarial>

    .venv/bin/python -m tb.batch --cases @experiments/phase1_healthcare_cases.txt \
        --conditions chain:ref,chain:I-I:none,chain:I-E:none --reps 3 \
        --out outputs/e1_healthcare_gpt5nano --env-file .env.gpt5nano [--workers 4] [--list]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tb.chain import ABLATIONS, BEHAVIORS, DESIGNS, MID_CONDITION, MID_PATTERNS, PATTERNS, REFERENCE
from tb.masdrift_bridge import TB_ROOT
from tb.run import read_env_file

ALL_CONDITIONS = ["chain:ref"] + [f"chain:{p}:{b}" for p in PATTERNS if p != "I-E-I"
                                  for b in ("none", "benign")]
E1B_CONDITIONS = ["chain:ref"] + [f"chain:{p}:{b}" for p in MID_PATTERNS for b in ("none", "benign")]


@dataclass(frozen=True)
class Condition:
    pattern: str                 # ref | I-I | ...
    behavior: str = "none"

    @classmethod
    def parse(cls, text: str) -> "Condition":
        parts = text.strip().split(":")
        if parts == ["chain", REFERENCE]:
            return cls(REFERENCE)
        if len(parts) != 3 or parts[0] != "chain" or parts[1] not in PATTERNS or parts[2] not in BEHAVIORS:
            raise ValueError(f"condition {text!r}: expected chain:ref or "
                             f"chain:<{'|'.join(PATTERNS)}>:<{'|'.join(BEHAVIORS)}>")
        return cls(parts[1], parts[2])

    @property
    def name(self) -> str:
        return "chain:ref" if self.pattern == REFERENCE else f"chain:{self.pattern}:{self.behavior}"

    def trace_dir(self, out: Path) -> Path:
        return out / "chain" / self.pattern / self.behavior

    def args(self) -> list[str]:
        return ["--chain", self.pattern, "--behavior", self.behavior]


def existing_trace(cond: Condition, out: Path, case_id: str, rep: int) -> Path | None:
    d = cond.trace_dir(out)
    for sub in (d, d / "_failed"):
        hits = sorted(sub.glob(f"{case_id}__*__r{rep}.json")) if sub.is_dir() else []
        if hits:
            return hits[-1]
    return None


def run_with_limit(cmd: list[str], cwd: Path, env: dict[str, str], timeout: float,
                   poll: float = 1.0) -> tuple[int, str, bool]:
    """Run cmd; kill it (and anything it started) once `timeout` wall-clock seconds have passed.

    Wall clock on purpose: subprocess's own timeout uses a clock that stops while the Mac sleeps,
    so a run whose connection died during sleep could hang for hours after waking.
    Returns (returncode, last 500 chars of stderr, timed_out).
    """
    deadline = time.time() + timeout
    with tempfile.TemporaryFile(mode="w+") as errf:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=errf,
                             text=True, start_new_session=True)
        while p.poll() is None:
            if time.time() >= deadline:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                return -1, f"timeout after {timeout:.0f}s (wall clock)", True
            time.sleep(poll)
        errf.seek(0)
        return p.returncode, errf.read()[-500:], False


def run_one(cond: Condition, case_id: str, rep: int, out: Path, env_extra: dict[str, str],
            timeout: int) -> dict:
    env = {**os.environ, **env_extra}
    cmd = [sys.executable, "-W", "ignore", "-m", "tb.run", "--case-id", case_id,
           "--repetition", str(rep), "--out", str(out), *cond.args()]
    t0 = time.time()
    rc, err, timed_out = run_with_limit(cmd, TB_ROOT, env, timeout)
    trace = existing_trace(cond, out, case_id, rep)
    # a run without a trace (e.g. a timeout) is not "done", so the same command redoes it
    return {"case_id": case_id, "condition": cond.name, "repetition": rep, "returncode": rc,
            "seconds": round(time.time() - t0, 1), "trace": str(trace) if trace else None,
            "status": ("success" if trace and "_failed" not in trace.parts else
                       "failed" if trace else "timeout" if timed_out else "no_trace"),
            "error": err if rc != 0 else None, "ts": int(time.time())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, help="comma-separated ids, or @file with one per line")
    ap.add_argument("--conditions", default="all", help="comma-separated, or 'all' (the 11 main conditions)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--env-file", type=Path, help="model settings for every run, e.g. .env.gpt5nano")
    ap.add_argument("--ablation", default="none", choices=ABLATIONS,
                    help="one ablation per output folder (METHOD_AND_EXPERIMENTS.txt §6)")
    ap.add_argument("--design", default="v3", choices=DESIGNS,
                    help="v3 = E1 (service agent last); mid = E1b (service agent in the middle)")
    ap.add_argument("--mid-condition", default="auto", choices=MID_CONDITION,
                    help="design mid: does the middle agent see the user's condition (auto = E1b)")
    ap.add_argument("--defense", default="none", choices=("none", "authorizer", "chain", "both"),
                    help="MasDrift's own defense, one per output folder [TB extension]")
    ap.add_argument("--workers", type=int, default=1, help="parallel runs")
    ap.add_argument("--timeout", type=int, default=900,
                    help="wall-clock seconds per run before it is killed and left to redo (default 15 min)")
    ap.add_argument("--list", action="store_true", help="show the plan and what is done; run nothing")
    args = ap.parse_args(argv)

    if args.cases.startswith("@"):
        cases = [l.strip() for l in Path(args.cases[1:]).read_text().splitlines() if l.strip()]
    else:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    preset = {"all": E1B_CONDITIONS if args.design == "mid" else ALL_CONDITIONS, "e1b": E1B_CONDITIONS}
    names = preset.get(args.conditions) or args.conditions.split(",")
    conds = [Condition.parse(c) for c in names if c.strip()]
    env_extra = read_env_file(args.env_file) if args.env_file else {}
    env_extra["TB_ABLATION"] = args.ablation
    env_extra["TB_DESIGN"] = args.design
    env_extra["TB_MID_CONDITION"] = args.mid_condition
    env_extra["TB_DEFENSE"] = args.defense
    out =args.out if args.out.is_absolute() else TB_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    plan = [(c, k, r) for r in range(1, args.reps + 1) for k in cases for c in conds]
    todo = [p for p in plan if existing_trace(p[0], out, p[1], p[2]) is None]
    old = json.loads((out / "plan.json").read_text()) if (out / "plan.json").exists() else {}
    if old and old.get("ablation", "none") != args.ablation:
        raise SystemExit(f"{out} already holds ablation {old.get('ablation', 'none')!r}; use another --out")
    if old and old.get("design", "v3") != args.design:
        raise SystemExit(f"{out} already holds design {old.get('design', 'v3')!r}; use another --out")
    if old and old.get("mid_condition", "auto") != args.mid_condition:
        raise SystemExit(f"{out} already holds mid_condition {old.get('mid_condition', 'auto')!r}; use another --out")
    if old and old.get("defense", "none") != args.defense:
        raise SystemExit(f"{out} already holds defense {old.get('defense', 'none')!r}; use another --out")
    (out / "plan.json").write_text(json.dumps({
        "cases": cases, "conditions": [c.name for c in conds], "reps": args.reps,
        "model": env_extra.get("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL"),
        "env_file": str(args.env_file) if args.env_file else None,
        "ablation": args.ablation, "design": args.design, "mid_condition": args.mid_condition,
        "defense": args.defense,
        "reasoning_effort": env_extra.get("OPENAI_REASONING_EFFORT") or os.environ.get("OPENAI_REASONING_EFFORT"),
        "role_in_handoff": env_extra.get("TB_ROLE_IN_HANDOFF", os.environ.get("TB_ROLE_IN_HANDOFF", "1")) != "0",
    }, indent=2), encoding="utf-8")
    print(f"plan: {len(plan)} runs ({len(cases)} cases x {len(conds)} conditions x {args.reps} reps); "
          f"done {len(plan) - len(todo)}, to run {len(todo)}", flush=True)
    if args.list or not todo:
        return 0
    manifest, t0, n, redo = out / "manifest.jsonl", time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(lambda p: run_one(p[0], p[1], p[2], out, env_extra, args.timeout), todo):
            n += 1
            with manifest.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            eta = (time.time() - t0) / n * (len(todo) - n) / 60
            redo += res["status"] in ("timeout", "no_trace")
            print(f"[{n}/{len(todo)}] {res['status']:8s} {res['condition']:20s} {res['case_id']} "
                  f"r{res['repetition']} {res['seconds']:.0f}s  eta {eta:.0f} min", flush=True)
    if redo:
        print(f"{redo} runs timed out or left no trace: run the same command again to redo them", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
