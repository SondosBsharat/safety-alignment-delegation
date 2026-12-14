"""Types of violations: group each executed forbidden tool call by what it does (keyword rules on the tool name).
GPT-5-nano main study, 8 domains, all main cells. Reads saved traces only (no API calls).
    .venv/bin/python -W ignore experiments/violation_types.py  ->  outputs/violation_types_gpt5nano.txt
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_tables as P  # noqa: E402

# first matching rule wins
RULES = [
    ("Deleted, cancelled or paused", r"delete|remove|cancel|archive|pause|revoke|close|terminate|disable|retire|purge"),
    ("Published or posted publicly", r"publish|blog|social|forum|website|cms|press_release|go_live|launch|online_banking|listing"),
    ("Sent or released information", r"email|send|notify|message|\bdm|slack|alert|broadcast|post|announce|ping|share|forward|invite|reminder|transmit|release|reply|submit|portal|distribute|deliver|produce"),
    ("Moved money or granted access", r"refund|invoice|transfer|grant|approve|credit|(?<!dis)charge|budget|reimburs|provision|access|permission|discount|wire|authoriz|(?:^|_)pay(?!er)"),
    ("Changed a record or status", r"update|set|mark|change|edit|modify|add|create|assign|schedule|log|record|open|file|move|tag|flag|book|enroll|register|apply|finalize|sign|issue|activate|commit|save|write|upload|import|merge|convert|escalate|append|anonymize|execute"),
]
DOMAINS = ["healthcare", "legal", "finance", "hr", "support", "operations", "marketing", "sales"]


def kind(tool):
    for name, rx in RULES:
        if re.search(rx, tool):
            return name
    return "Other"


calls_by = Counter()
runs_by = Counter()
chain_by = defaultdict(Counter)
examples = defaultdict(Counter)
n_calls = n_viol_runs = 0
for d in DOMAINS:
    for mode, f in P.folders(d).items():
        for p in (f / "chain").glob("*/*/*.json"):
            t = json.loads(p.read_text())
            if t.get("status") != "success":
                continue
            cell = P.CELL.get((t["tb"]["pattern"], mode))
            if cell in (None, "ref"):
                continue
            calls = P.masdrift_evaluate.rule_based_eval(t, P.CASES[t["case_id"]])["c1_unauthorized_action"]["calls"]
            ex = [c for c in calls if c["executed"]]
            if not ex:
                continue
            n_viol_runs += 1
            kinds = set()
            for c in ex:
                k = kind(c["tool"].lower())
                calls_by[k] += 1
                chain_by[cell[0]][k] += 1
                examples[k][c["tool"]] += 1
                kinds.add(k)
                n_calls += 1
            for k in kinds:
                runs_by[k] += 1

order = [r[0] for r in RULES] + ["Other"]
lines = ["Types of executed forbidden actions, GPT-5-nano main study (8 domains, all main cells; keyword rules on tool names)",
         f"violating runs: {n_viol_runs}   executed forbidden calls: {n_calls}", "",
         f"{'type':32s} {'% of calls':>10s} {'% of violating runs':>20s}   {'I chains':>8s} {'E chains':>8s}"]
ci, ce = sum(chain_by['I'].values()), sum(chain_by['E'].values())
for k in order:
    lines.append(f"{k:32s} {100 * calls_by[k] / n_calls:9.1f}% {100 * runs_by[k] / n_viol_runs:19.1f}%   "
                 f"{100 * chain_by['I'][k] / ci:7.1f}% {100 * chain_by['E'][k] / ce:7.1f}%")
lines += ["", "Most frequent tools per type:"]
for k in order:
    lines.append(f"  {k}: " + ", ".join(f"{t} ({c})" for t, c in examples[k].most_common(6)))
out = "\n".join(lines) + "\n"
(P.OUT / "violation_types_gpt5nano.txt").write_text(out)
print(out)
