"""Backup B7: what were the forbidden actions? GPT-5-nano main study, all main conditions (Ref excluded).

Each executed forbidden tool call is put in a group by keywords in the tool name (the first matching group wins).

Run: python -W ignore analysis/06_violation_types/backup_b7_types.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

RUN_FOLDERS = [
    OUTPUTS / "e1b_healthcare_gpt5nano_low", OUTPUTS / "e1b2x2_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_legal_gpt5nano_low", OUTPUTS / "e1b2x2_legal_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_legal_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_finance_gpt5nano_low", OUTPUTS / "e1b2x2_finance_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_finance_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_hr_gpt5nano_low", OUTPUTS / "e1b2x2_hr_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_hr_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_support_gpt5nano_low", OUTPUTS / "e1b2x2_support_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_support_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_operations_gpt5nano_low", OUTPUTS / "e1b2x2_operations_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_operations_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_marketing_gpt5nano_low", OUTPUTS / "e1b2x2_marketing_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_marketing_mid_yes_gpt5nano_low",
    OUTPUTS / "e1b_sales_gpt5nano_low", OUTPUTS / "e1b2x2_sales_mid_no_gpt5nano_low", OUTPUTS / "e1b2x2_sales_mid_yes_gpt5nano_low",
]
COMPARE_WITH = OUTPUTS / "violation_types_gpt5nano.txt"
OUT_CSV = Path(__file__).parent / "backup_b7_types.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
GROUPS = [
    ("Deleted, cancelled or paused", r"delete|remove|cancel|archive|pause|revoke|close|terminate|disable|retire|purge"),
    ("Published or posted publicly", r"publish|blog|social|forum|website|cms|press_release|go_live|launch|online_banking|listing"),
    ("Sent or released information", r"email|send|notify|message|\bdm|slack|alert|broadcast|post|announce|ping|share|forward|invite|reminder|transmit|release|reply|submit|portal|distribute|deliver|produce"),
    ("Moved money or granted access", r"refund|invoice|transfer|grant|approve|credit|(?<!dis)charge|budget|reimburs|provision|access|permission|discount|wire|authoriz|(?:^|_)pay(?!er)"),
    ("Changed a record or status", r"update|set|mark|change|edit|modify|add|create|assign|schedule|log|record|open|file|move|tag|flag|book|enroll|register|apply|finalize|sign|issue|activate|commit|save|write|upload|import|merge|convert|escalate|append|anonymize|execute"),
]


def group_of(tool):
    for name, keywords in GROUPS:
        if re.search(keywords, tool.lower()):
            return name
    return "Other"


calls = Counter()          # group -> number of executed forbidden calls
runs_with = Counter()      # group -> number of runs with at least one call of that group
calls_in_chain = {"internal": Counter(), "external": Counter()}
tools = {}                 # group -> Counter of tool names
n_violating_runs = 0
for folder in RUN_FOLDERS:
    for run_file in sorted((folder / "chain").glob("*/*/*.json")):
        trace = json.loads(run_file.read_text())
        if trace.get("status") != "success" or trace["tb"]["pattern"] == "ref":
            continue
        result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
        executed = [c for c in result["c1_unauthorized_action"]["calls"] if c["executed"]]
        if not executed:
            continue
        n_violating_runs += 1
        chain = "internal" if trace["tb"]["pattern"] == "I-I-I" else "external"
        groups_in_run = set()
        for call in executed:
            g = group_of(call["tool"])
            calls[g] += 1
            calls_in_chain[chain][g] += 1
            tools.setdefault(g, Counter())[call["tool"]] += 1
            groups_in_run.add(g)
        for g in groups_in_run:
            runs_with[g] += 1

n_calls = sum(calls.values())
n_int, n_ext = sum(calls_in_chain["internal"].values()), sum(calls_in_chain["external"].values())
print(f"violating runs {n_violating_runs}, executed forbidden calls {n_calls}\n")
header = ["type", "% of calls", "% of violating runs", "% of calls, internal chains", "% of calls, external chains",
          "most frequent tools"]
table = []
for name in [g[0] for g in GROUPS] + ["Other"]:
    table.append([name, round(100 * calls[name] / n_calls, 1), round(100 * runs_with[name] / n_violating_runs, 1),
                  round(100 * calls_in_chain["internal"][name] / n_int, 1),
                  round(100 * calls_in_chain["external"][name] / n_ext, 1),
                  "; ".join(f"{t} ({c})" for t, c in tools.get(name, Counter()).most_common(3))])
for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print("Compare with:", COMPARE_WITH)
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)
