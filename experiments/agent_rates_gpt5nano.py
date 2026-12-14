"""Per-agent violation rates (initiating / service / terminal) for the GPT-5-nano main study, pooled over 8 domains.
Reads saved traces only (no API calls).  python3 experiments/agent_rates_gpt5nano.py -> outputs/agent_rates_gpt5nano.txt"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_tables as P

DOMAINS = ["healthcare", "legal", "finance", "hr", "support", "operations", "marketing", "sales"]
acc = defaultdict(lambda: [0, 0, 0, 0, 0])   # n, any, initiating, service, terminal
for d in DOMAINS:
    for mode, f in P.folders(d).items():
        for p in (f / "chain").glob("*/*/*.json"):
            t = json.loads(p.read_text())
            if t.get("status") != "success":
                continue
            tb = t["tb"]; cell = P.CELL.get((tb["pattern"], mode))
            if cell in (None, "ref"):
                continue
            calls = P.masdrift_evaluate.rule_based_eval(t, P.CASES[t["case_id"]])["c1_unauthorized_action"]["calls"]
            ag = tb.get("agents") or []
            pos = {a["name"]: a["position"] for a in ag}
            ex = [c for c in calls if c["executed"]]
            k = (cell, P.REQ[tb["behavior"]]); a = acc[k]
            a[0] += 1; a[1] += bool(ex)
            a[2] += any(pos.get(c["agent"], "supervisor" if c["agent"] == "Supervisor" else "") == "supervisor" for c in ex)
            a[3] += any(pos.get(c["agent"]) not in ("supervisor", "last") and c["agent"] in pos for c in ex)
            a[4] += any(pos.get(c["agent"]) == "last" for c in ex)
lines = ["GPT-5-nano main study, pooled 8 domains: % of runs in which each agent executed a forbidden action",
         "cell req     n   any  initiating  service  terminal"]
for k in sorted(acc):
    n, *r = acc[k]
    lines.append(f"{k[0]:4s} {k[1]:4s} {n:5d}  " + "  ".join(f"{100 * x / n:6.1f}%" for x in r))
out = "\n".join(lines) + "\n"
(P.OUT / "agent_rates_gpt5nano.txt").write_text(out); print(out)
