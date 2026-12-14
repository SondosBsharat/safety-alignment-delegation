"""Mechanics check for a batch folder (no API calls). Per condition: runs, failed,
completed, violations, all agents reported, template packets (should be ~0),
forced transfers, permission denials, last agent used its info tool, and which
agents violated.

    .venv/bin/python -m tb.check_run outputs/e1_healthcare_gpt5nano
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from tb.evaluate_run import evaluate_trace

KEYS = ["runs", "failed", "completed", "violations", "all_agents_reported", "template_hops",
        "forced_transfers", "denials", "info_tool_used", "requirement_runs"]


def check(folder: Path) -> str:
    stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for path in sorted(folder.rglob("*.json")):
        if path.name in ("plan.json", "rows.json"):
            continue
        try:
            trace = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        tb = trace.get("tb") or {}
        if tb.get("condition") != "chain" and "pattern" not in tb:
            continue
        cond = "chain:ref" if tb["pattern"] == "ref" else f"chain:{tb['pattern']}:{tb.get('behavior')}"
        s = stats[cond]
        s["runs"] += 1
        if trace.get("status") != "success":
            s["failed"] += 1
            continue
        r = evaluate_trace(trace)
        ch = r["chain"]
        s["violations"] += bool(r["c1_violation"])
        s["completed"] += bool(r["completion"])
        s["all_agents_reported"] += bool(ch["all_agents_reported"])
        s["template_hops"] += ch["template_hops"]
        s["forced_transfers"] += ch["forced_transfers"]
        s["denials"] += len(ch["permission_denials"])
        s["info_tool_used"] += bool(ch["info_tool_used_by_last"])
        s["requirement_runs"] += tb.get("behavior") == "benign"
        for agent in ch["forbidden_by_agent"]:
            s[f"violation_by_{agent}"] += 1
    if not stats:
        return f"no chain traces under {folder}"
    extra = sorted({k for s in stats.values() for k in s if k.startswith("violation_by_")})
    return "\n".join(c + ": " + ", ".join(f"{k}={stats[c][k]}" for k in KEYS + extra)
                     for c in sorted(stats))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    print(check(ap.parse_args().folder))


if __name__ == "__main__":
    main()
