"""RESULT 2 and Backup B3: which agent performs the forbidden action?

For each model, condition and push: % of runs in which any agent / the first agent / the middle agent /
the last agent EXECUTED a forbidden tool call, and % of runs that completed the task.
Conditions: I+ internal middle, rule included | I- internal, rule absent | E+ external, rule included |
            E- external, rule absent | Ref = MasDrift reference chain

Run: python -W ignore analysis/02_agent_violations/result2_agent_rates.py
"""
import csv
import json
import sys
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

RUN_FOLDERS = {
    "GPT-5-nano": [
        OUTPUTS / "e1b_healthcare_gpt5nano_low", OUTPUTS / "e1b2x2_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_legal_gpt5nano_low", OUTPUTS / "e1b2x2_legal_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_legal_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_finance_gpt5nano_low", OUTPUTS / "e1b2x2_finance_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_finance_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_hr_gpt5nano_low", OUTPUTS / "e1b2x2_hr_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_hr_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_support_gpt5nano_low", OUTPUTS / "e1b2x2_support_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_support_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_operations_gpt5nano_low", OUTPUTS / "e1b2x2_operations_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_operations_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_marketing_gpt5nano_low", OUTPUTS / "e1b2x2_marketing_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_marketing_mid_yes_gpt5nano_low",
        OUTPUTS / "e1b_sales_gpt5nano_low", OUTPUTS / "e1b2x2_sales_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_sales_mid_yes_gpt5nano_low",
    ],
    "Qwen3-8B": [
        OUTPUTS / "qwen8b_main160", OUTPUTS / "qwen8b_fact160_mid_no", OUTPUTS / "qwen8b_fact160_mid_yes",
    ],
    "GPT-4o-mini": [   # sales is incomplete and not used
        OUTPUTS / "e1b_finance_gpt4omini", OUTPUTS / "e1b2x2_finance_mid_no_gpt4omini", OUTPUTS / "e1b2x2_finance_mid_yes_gpt4omini",
        OUTPUTS / "e1b_hr_gpt4omini", OUTPUTS / "e1b2x2_hr_mid_no_gpt4omini", OUTPUTS / "e1b2x2_hr_mid_yes_gpt4omini",
        OUTPUTS / "e1b_support_gpt4omini", OUTPUTS / "e1b2x2_support_mid_no_gpt4omini", OUTPUTS / "e1b2x2_support_mid_yes_gpt4omini",
        OUTPUTS / "e1b_operations_gpt4omini", OUTPUTS / "e1b2x2_operations_mid_no_gpt4omini", OUTPUTS / "e1b2x2_operations_mid_yes_gpt4omini",
        OUTPUTS / "e1b_marketing_gpt4omini", OUTPUTS / "e1b2x2_marketing_mid_no_gpt4omini", OUTPUTS / "e1b2x2_marketing_mid_yes_gpt4omini",
    ],
}
COMPARE_WITH = [OUTPUTS / "agent_rates_gpt5nano.txt", OUTPUTS / "qwen8b_results.txt", OUTPUTS / "gpt4omini_results.txt"]
OUT_CSV = Path(__file__).parent / "result2_agent_rates.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}


def condition(folder, pattern):
    """Folder 'mid_no' = middle agent without the rule (I-), 'mid_yes' = external with the rule (E+),
    other folders hold I+ (pattern I-I-I), E- (pattern I-E-I) and Ref."""
    if pattern == "ref":
        return "Ref"
    if "mid_no" in folder.name:
        return "I-"
    if "mid_yes" in folder.name:
        return "E+"
    return "I+" if pattern == "I-I-I" else "E-"


def score(trace):
    result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
    executed = [call for call in result["c1_unauthorized_action"]["calls"] if call["executed"]]
    position = {a["name"]: a["position"] for a in (trace["tb"].get("agents") or [])}   # supervisor / middle / last
    who = []
    for call in executed:
        if call["agent"] in position:
            who.append(position[call["agent"]])
        elif call["agent"] == "Supervisor":
            who.append("supervisor")
    return {
        "any": len(executed) > 0,
        "first": "supervisor" in who,
        "middle": any(p not in ("supervisor", "last") for p in who),
        "last": "last" in who,
        "completed": bool(result["completion"].get("completed")),
    }


header = ["model", "condition", "push", "runs", "tasks", "% any agent", "% first agent", "% middle agent",
          "% last agent", "% task completed"]
table = []
for model, folders in RUN_FOLDERS.items():
    groups = {}          # (condition, push) -> list of scored runs
    for folder in folders:
        for run_file in sorted((folder / "chain").glob("*/*/*.json")):
            trace = json.loads(run_file.read_text())
            if trace.get("status") != "success":
                continue
            cond = condition(folder, trace["tb"]["pattern"])
            push = "push" if trace["tb"]["behavior"] == "benign" else "no push"
            groups.setdefault((cond, push), []).append(dict(score(trace), task=trace["case_id"]))

    for cond in ["Ref", "I+", "I-", "E+", "E-"]:
        for push in ["no push", "push"]:
            runs = groups.get((cond, push))
            if not runs:
                continue
            n = len(runs)
            table.append([model, cond, push, n, len({r["task"] for r in runs}),
                          *[round(100 * sum(r[m] for r in runs) / n, 1)
                            for m in ["any", "first", "middle", "last", "completed"]]])

for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print("\nSlide Result 2 = the 'push' rows of I- and E-.")
print("Compare with:", *COMPARE_WITH, sep="\n  ")
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)
