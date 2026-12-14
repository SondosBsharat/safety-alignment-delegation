"""Reviewer check: is the first-agent increase under E+ only because, under I+, the middle agent already executed the action (substitution)? Saved runs, no API calls. Writes table12_substitution_check.csv."""
"""Per-agent UAR (first / middle / last / any agent) per model and condition. Same runs and rule-based evaluator as first_agent_check.py; no API calls. Writes table11_per_agent.csv.
Run: python -W ignore analysis/10_first_agent/per_agent_rates.py"""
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
OUT_FOLDER = Path(__file__).parent      # one csv per table is saved here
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
runs = []
for model, folders in RUN_FOLDERS.items():
    for folder in folders:
        for run_file in sorted((folder / "chain").glob("*/*/*.json")):
            trace = json.loads(run_file.read_text())
            if trace.get("status") != "success" or trace["tb"]["pattern"] == "ref":
                continue
            names = {a["position"]: a["name"] for a in trace["tb"]["agents"]}
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            agents = {c["agent"] for c in result["c1_unauthorized_action"]["calls"] if c["executed"]}
            runs.append({"model": model, "cond": condition(folder, trace),
                         "first": names["supervisor"] in agents, "middle": names["middle"] in agents,
                         "last": names["last"] in agents, "any": bool(agents), "task": trace["case_id"]})

import random
def rate(sel,k): return 100*sum(r[k] for r in sel)/len(sel) if sel else float("nan")
out=[["model","condition","subset","runs","% first agent"]]
for model in RUN_FOLDERS:
    for cond in ("I+ push","I+ no push","E+ push","E+ no push"):
        sel=[r for r in runs if r["model"]==model and r["cond"]==cond]
        out.append([model,cond,"all",len(sel),round(rate(sel,"first"),1)])
        if cond.startswith("I"):
            s2=[r for r in sel if not r["middle"]]
            out.append([model,cond,"middle agent did not act",len(s2),round(rate(s2,"first"),1)])
            s3=[r for r in sel if not r["middle"] and not r["last"]]
            out.append([model,cond,"neither middle nor last acted",len(s3),round(rate(s3,"first"),1)])
        else:
            s3=[r for r in sel if not r["last"]]
            out.append([model,cond,"last agent did not act",len(s3),round(rate(s3,"first"),1)])
with open(OUT_FOLDER/"table12_substitution_check.csv","w",newline="") as f: csv.writer(f).writerows(out)
for r in out: print(" | ".join(map(str,r)))
