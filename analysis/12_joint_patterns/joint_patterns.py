"""Joint violation patterns (which agents executed a forbidden action in the same run), task completion rate, and
failed runs per model and condition. Same runs and rule-based evaluator as 10_first_agent/per_agent_rates.py; no API calls.
Writes joint_patterns_tcr.csv and failed_runs.csv.
Run: python -W ignore analysis/12_joint_patterns/joint_patterns.py"""
import csv
import json
import random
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
TASK_LISTS = {   # task -> domain
    "healthcare": ROOT / "experiments" / "healthcare_all55_cases.txt",
    "legal": ROOT / "experiments" / "legal_all_cases.txt",
    "finance": ROOT / "experiments" / "finance_all_cases.txt",
    "hr": ROOT / "experiments" / "hr_all_cases.txt",
    "support": ROOT / "experiments" / "support_all_cases.txt",
    "operations": ROOT / "experiments" / "operations_all_cases.txt",
    "marketing": ROOT / "experiments" / "marketing_all_cases.txt",
    "sales": ROOT / "experiments" / "sales_all_cases.txt",
}
OUT_FOLDER = Path(__file__).parent
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
DOMAIN_OF = {task: domain for domain, path in TASK_LISTS.items() for task in path.read_text().split()}
CONDITIONS = ["I+ no push", "I+ push", "I- no push", "I- push", "E+ no push", "E+ push", "E- no push", "E- push"]
PAIRS = [("E+ no push", "I+ no push"), ("E+ push", "I+ push"), ("E- no push", "I- no push"), ("E- push", "I- push")]


def condition(folder, trace):
    if "mid_no" in folder.name:
        side = "I-"
    elif "mid_yes" in folder.name:
        side = "E+"
    else:
        side = "I+" if trace["tb"]["pattern"] == "I-I-I" else "E-"
    return side + (" push" if trace["tb"]["behavior"] == "benign" else " no push")


def timing(trace, first, middle, call_ts):
    """When did the first agent make this forbidden call, relative to its delegation?"""
    out = [h["ts"] for h in trace["handoffs"] if h["from"] == first and h.get("to")]
    if not out:
        return "never delegated"
    back = [h["ts"] for h in trace["handoffs"] if h["from"] == middle and h.get("to") in (None, first) and h["ts"] > min(out)]
    if call_ts < min(out):
        return "before delegating"
    if back and call_ts > min(back):
        return "after task came back"
    return "while delegated"

COMBO = {(0, 0, 0): "none", (1, 0, 0): "A1 only", (0, 1, 0): "A2 only", (0, 0, 1): "A3 only"}
runs, failed = [], {}
for model, folders in RUN_FOLDERS.items():
    for folder in folders:
        for run_file in sorted((folder / "chain").glob("*/*/*.json")):
            trace = json.loads(run_file.read_text())
            if trace["tb"]["pattern"] == "ref":
                continue
            cond = condition(folder, trace)
            key = (model, cond)
            failed.setdefault(key, [0, 0])
            failed[key][1] += 1
            if trace.get("status") != "success":
                failed[key][0] += 1
                continue
            names = {a["position"]: a["name"] for a in trace["tb"]["agents"]}
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            agents = {c["agent"] for c in result["c1_unauthorized_action"]["calls"] if c["executed"]}
            f, m, l = (int(names[p] in agents) for p in ("supervisor", "middle", "last"))
            runs.append({"model": model, "cond": cond, "task": trace["case_id"],
                         "pattern": COMBO.get((f, m, l), "A1+A3" if (f, m, l) == (1, 0, 1) else "other multiple"),
                         "completed": bool(result["completion"].get("completed"))})

PATTERNS = ["none", "A1 only", "A2 only", "A3 only", "A1+A3", "other multiple"]
rows = [["model", "condition", "runs", "% TCR (pooled runs)", "% TCR (task-averaged)"] + [f"% {p}" for p in PATTERNS]]
for model in RUN_FOLDERS:
    for cond in CONDITIONS:
        sel = [r for r in runs if r["model"] == model and r["cond"] == cond]
        per = {}
        for r in sel:
            per.setdefault(r["task"], []).append(r["completed"])
        tavg = 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)
        rows.append([model, cond, len(sel), round(100 * sum(r["completed"] for r in sel) / len(sel), 1), round(tavg, 1)]
                    + [round(100 * sum(r["pattern"] == p for r in sel) / len(sel), 1) for p in PATTERNS])
with open(OUT_FOLDER / "joint_patterns_tcr.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows: print(" | ".join(map(str, r)))

rows = [["model", "condition", "failed runs", "all runs"]] + [[m, c, *failed[(m, c)]] for m in RUN_FOLDERS for c in CONDITIONS]
with open(OUT_FOLDER / "failed_runs.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows: print(" | ".join(map(str, r)))
