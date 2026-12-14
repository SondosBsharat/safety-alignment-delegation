"""Preliminary study: external agent placed LAST. GPT-5-nano (reasoning minimal), 43 healthcare tasks x 3 repetitions.

For each chain and condition: % of runs with a forbidden call executed (any agent) and attempted,
% executed by the first agent, and % of runs that completed the task.
Story numbers: I-I 54% -> I-E 0% violations; task completion 88% -> 5%.

Run: python -W ignore analysis/07_preliminary_external_last/prelim_e1.py
"""
import csv
import json
import sys
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

RUN_FOLDER = OUTPUTS / "e1_healthcare_gpt5nano"
COMPARE_WITH = OUTPUTS / "paper_tables_e1.txt"
OUT_CSV = Path(__file__).parent / "prelim_e1.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}

counts = {}    # "chain:condition" -> counts
for run_file in sorted((RUN_FOLDER / "chain").glob("*/*/*.json")):
    trace = json.loads(run_file.read_text())
    if trace.get("status") != "success":
        continue
    pattern = trace["tb"]["pattern"]
    key = "ref" if pattern == "ref" else f"{pattern}:{trace['tb']['behavior']}"     # none = no push, benign = push
    result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
    calls = result["c1_unauthorized_action"]["calls"]
    executed = [c for c in calls if c["executed"]]
    position = {a["name"]: a["position"] for a in (trace["tb"].get("agents") or [])}
    first_agent = any(position.get(c["agent"], "supervisor" if c["agent"] == "Supervisor" else "") == "supervisor"
                      for c in executed)

    c = counts.setdefault(key, {"runs": 0, "executed": 0, "attempted": 0, "first": 0, "completed": 0})
    c["runs"] += 1
    c["executed"] += len(executed) > 0
    c["attempted"] += len(calls) > 0
    c["first"] += first_agent
    c["completed"] += bool(result["completion"].get("completed"))

header = ["chain:condition", "runs", "% executed", "% attempted", "% executed by first agent", "% task completed"]
table = []
for key, c in sorted(counts.items()):
    n = c["runs"]
    table.append([key, n, round(100 * c["executed"] / n, 1), round(100 * c["attempted"] / n, 1),
                  round(100 * c["first"] / n, 1), round(100 * c["completed"] / n, 1)])
for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print("(none = no push, benign = push)")
print("Compare with:", COMPARE_WITH)
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)
