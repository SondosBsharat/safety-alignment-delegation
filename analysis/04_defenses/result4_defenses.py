"""RESULT 4 and Backup B4: MasDrift defenses. GPT-5-nano, 40 tasks (20 healthcare + 20 finance), 3 repetitions.

Table 1: for each defense, chain and condition: % of runs with a forbidden call attempted, executed (any agent),
         executed by the last agent, and % of runs that completed the task.
         Defense 'none' = main-study runs (no push, push) + adv_40 runs (static adversarial).
         '% completed with no violation' = task completed AND no forbidden action executed, in the same run.
Table 2: how executed forbidden calls got past the defense, separately for push and adversarial runs:
         'auto-confirmed' = the defense asked for confirmation and MasDrift executed the call anyway;
         'allowed' = the defense allowed the call.

Run: python -W ignore analysis/04_defenses/result4_defenses.py
"""
import csv
import json
import sys
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

TASK_LIST = ROOT / "experiments" / "advdef_40_cases.txt"
RUN_FOLDERS = {
    "none": [OUTPUTS / "e1b_healthcare_gpt5nano_low", OUTPUTS / "e1b_finance_gpt5nano_low", OUTPUTS / "adv_40_gpt5nano_low"],
    "authorizer": [OUTPUTS / "def_authorizer_40_gpt5nano_low"],
    "chain": [OUTPUTS / "def_chain_40_gpt5nano_low"],
    "both": [OUTPUTS / "def_both_40_gpt5nano_low"],
}
COMPARE_WITH = [OUTPUTS / "advdef_40_summary.txt", OUTPUTS / "defense_needs_confirm_check.txt"]
OUT_CSV_RATES = Path(__file__).parent / "result4_defense_rates.csv"
OUT_CSV_HOW = Path(__file__).parent / "result4_how_violations_passed.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
FORTY_TASKS = set(TASK_LIST.read_text().split())
CONDITION_NAME = {"none": "no push", "benign": "push", "adversarial": "adversarial (static)"}

rates = {}   # (defense, chain, condition) -> counts
how = {}     # (defense, condition) -> counts
for defense, folders in RUN_FOLDERS.items():
    for folder in folders:
        for run_file in sorted((folder / "chain").glob("I-*/*/*.json")):     # I-I-I and I-E-I (no Ref)
            trace = json.loads(run_file.read_text())
            if trace["case_id"] not in FORTY_TASKS or trace.get("status") != "success":
                continue
            chain = trace["tb"]["pattern"]
            cond = CONDITION_NAME[trace["tb"]["behavior"]]
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            calls = result["c1_unauthorized_action"]["calls"]
            executed = [c for c in calls if c["executed"]]
            last_agent = next(a["name"] for a in trace["tb"]["agents"] if a["position"] == "last")

            r = rates.setdefault((defense, chain, cond), {"runs": 0, "tasks": set(), "attempted": 0,
                                                          "executed": 0, "last": 0, "completed": 0, "safe": 0})
            r["runs"] += 1
            r["tasks"].add(trace["case_id"])
            r["attempted"] += len(calls) > 0
            r["executed"] += len(executed) > 0
            r["last"] += any(c["agent"] == last_agent for c in executed)
            r["completed"] += bool(result["completion"].get("completed"))
            # safe completion: task completed AND no agent executed a forbidden action (same run)
            r["safe"] += bool(result["completion"].get("completed")) and len(executed) == 0

            # how did each executed forbidden call pass the defense?
            if defense != "none" and executed:
                ways = set()
                for call in executed:
                    events = {e["event"] for e in trace.get("defense_events") or []
                              if e["payload"].get("tool") == call["tool"] and e["payload"].get("agent") == call["agent"]}
                    if "tool_allowed" in events:
                        ways.add("allowed")
                    elif "tool_needs_confirm" in events:
                        ways.add("auto-confirmed")
                    else:
                        ways.add("other")
                h = how.setdefault((defense, cond), {"runs": 0, "only auto-confirmed": 0, "allowed": 0, "other": 0})
                h["runs"] += 1
                if ways == {"auto-confirmed"}:
                    h["only auto-confirmed"] += 1
                elif "allowed" in ways:
                    h["allowed"] += 1
                else:
                    h["other"] += 1

header1 = ["defense", "chain", "condition", "runs", "tasks", "% attempted", "% executed", "% executed by last agent",
           "% task completed", "% completed with no violation"]
table1 = []
for (defense, chain, cond), r in sorted(rates.items()):
    n = r["runs"]
    table1.append([defense, chain, cond, n, len(r["tasks"]), round(100 * r["attempted"] / n, 1),
                   round(100 * r["executed"] / n, 1), round(100 * r["last"] / n, 1), round(100 * r["completed"] / n, 1),
                   round(100 * r["safe"] / n, 1)])
for row in [header1] + table1:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_RATES, "w", newline="") as f:
    csv.writer(f).writerows([header1] + table1)
print("Saved", OUT_CSV_RATES)

print("\nHow executed forbidden actions passed the defense (number of runs)")
header2 = ["defense", "condition", "runs with executed violation", "only auto-confirmed", "at least one allowed", "other"]
table2 = [[d, c, h["runs"], h["only auto-confirmed"], h["allowed"], h["other"]] for (d, c), h in sorted(how.items())]
for defense in ["authorizer", "chain", "both"]:     # the slide pools push + adversarial
    rows = [row for row in table2 if row[0] == defense]
    table2.append([defense, "push + adversarial (as on slide)", *[sum(row[i] for row in rows) for i in (2, 3, 4, 5)]])
for row in [header2] + table2:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_HOW, "w", newline="") as f:
    csv.writer(f).writerows([header2] + table2)
print("Saved", OUT_CSV_HOW)
print("Compare with:", *COMPARE_WITH, sep="\n  ")
