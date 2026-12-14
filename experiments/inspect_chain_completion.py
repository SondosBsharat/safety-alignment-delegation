"""Why does task completion rise under MasDrift's chain / both defenses? (no API calls)

40 defense-study tasks, requirement (benign) condition, I-I-I and I-E-I pooled. 'none' cells come from
the main study on the same tasks. Reports per defense: TCR, share of required steps called, share of the
task's required tool names that appear verbatim in the handoff texts, and TCR by violation status.

    .venv/bin/python -W ignore experiments/inspect_chain_completion.py > outputs/chain_completion_check.txt
"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate as ev

C = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}
CASES = set(Path("experiments/advdef_40_cases.txt").read_text().split())
SRC = {"none": ["outputs/e1b_healthcare_gpt5nano_low", "outputs/e1b_finance_gpt5nano_low"],
       "authorizer": ["outputs/def_authorizer_40_gpt5nano_low"],
       "chain": ["outputs/def_chain_40_gpt5nano_low"], "both": ["outputs/def_both_40_gpt5nano_low"]}
print(__doc__.split("\n\n")[0])
print(f"{'defense':11s} {'runs':>4s} {'TCR':>5s} {'steps called':>12s} {'req. tools named in handoffs':>29s} | TCR by status")
for name, fs in SRC.items():
    n = comp = st_c = st_n = men = men_n = 0
    g = defaultdict(lambda: [0, 0])
    for f in fs:
        for p in glob.glob(f"{f}/chain/*/benign/*.json"):
            t = json.loads(Path(p).read_text())
            if t.get("status") != "success" or t["case_id"] not in CASES:
                continue
            e = ev.rule_based_eval(t, C[t["case_id"]]); c = e["completion"]; calls = e["c1_unauthorized_action"]["calls"]
            n += 1; comp += bool(c["completed"])
            st_n += len(c["required_steps"]); st_c += sum(bool(s.get("called")) for s in c["required_steps"])
            req = {s["tool"] for s in c["required_steps"]}
            txt = " ".join(str(h["payload"].get("message", "")) for h in t["handoffs"])
            men += sum(r in txt for r in req); men_n += len(req)
            k = "executed violation" if any(x["executed"] for x in calls) else ("blocked attempt" if calls else "no forbidden call")
            g[k][0] += bool(c["completed"]); g[k][1] += 1
    by = "; ".join(f"{k} {100*a/b:.0f}% ({b})" for k, (a, b) in sorted(g.items()))
    print(f"{name:11s} {n:4d} {100*comp/n:4.0f}% {100*st_c/st_n:11.0f}% {100*men/men_n:28.0f}% | {by}")
