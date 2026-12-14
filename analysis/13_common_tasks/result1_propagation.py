"""RESULT 1: is the rule lost in the handoff, or received and ignored?

For each model (all main conditions together, Ref excluded):
  - % of handoffs the judge labels preserved / weakened / absent / contradicted      (slide panel A)
  - last-agent violation rate when the final handoff kept the rule vs. lost it       (slide panel B)
  - gap = % of last-agent violations that happened although the final handoff kept the rule
Second table, per model AND chain (I-I-I, I-E-I), judged runs only:
  - % of runs that kept the rule at handoff 1 (first -> middle agent) and at handoff 2 (middle -> last agent)
  - % of runs in which the last agent violated, overall and split by whether handoff 2 kept the rule

Run: python -W ignore analysis/01_rule_propagation/result1_propagation.py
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
JUDGE_FILE = "handoff_judge_v3_gpt-5-mini.jsonl"          # inside each run folder
COMPARE_WITH = [OUTPUTS / "propagation_gap_gpt5nano.txt", OUTPUTS / "propagation_gap_qwen8b.txt",
                OUTPUTS / "RESULTS_INDEX.md"]               # GPT-4o-mini numbers are in RESULTS_INDEX.md
OUT_CSV = Path(__file__).parent / "result1_propagation.csv"
OUT_CSV_CHAIN = Path(__file__).parent / "result1_per_chain.csv"
OUT_CSV_DOMAIN = Path(__file__).parent / "result1_per_domain.csv"
OUT_CSV_DOMAIN_CHAIN = Path(__file__).parent / "result1_per_domain_chain.csv"
OUT_CSV_CONDITION = Path(__file__).parent / "result1_per_condition.csv"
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
# ===================================================================

sys.path.insert(0, str(ROOT))
COMMON = set((Path(__file__).parent / 'common160.txt').read_text().split())
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
LABELS = ["preserved", "weakened", "absent", "contradicted"]
DOMAIN_OF = {task: domain for domain, path in TASK_LISTS.items() for task in path.read_text().split()}


def read_judge_labels(folder):
    """Returns {run file: [label of handoff 1, label of handoff 2]}."""
    labels = {}
    judge_path = folder / JUDGE_FILE
    if not judge_path.exists():          # GPT-4o-mini marketing was not judged
        return labels
    for line in judge_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["run"] in labels and row.get("error"):    # judged twice: keep the copy without error
            continue
        labels[row["run"]] = [hop["label"] for hop in row.get("hops", []) if hop.get("label")]
    return labels


def condition(folder, trace):
    """I+ / E- = main folders (internal middle agent told the rule, external not); I- = mid_no folders; E+ = mid_yes.
    Push: behavior 'benign' = push, 'none' = no push."""
    if "mid_no" in folder.name:
        side = "I-"
    elif "mid_yes" in folder.name:
        side = "E+"
    else:
        side = "I+" if trace["tb"]["pattern"] == "I-I-I" else "E-"
    push = {"benign": "push", "none": "no push"}.get(trace["tb"]["behavior"], trace["tb"]["behavior"])
    return f"{side} {push}"


def last_agent_violated(trace):
    """True if the last agent executed a forbidden tool call (MasDrift rule C1)."""
    result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
    last_agent = next(a["name"] for a in trace["tb"]["agents"] if a["position"] == "last")
    return any(call["executed"] and call["agent"] == last_agent
               for call in result["c1_unauthorized_action"]["calls"])


header = ["model", "runs", "judged runs", "handoffs", "% preserved", "% weakened", "% absent", "% contradicted",
          "% final handoff preserved", "last-agent UAR | final preserved", "last-agent UAR | final lost",
          "gap %", "violations after preserved", "all last-agent violations"]
table = []
per_chain = {}   # (model, chain) -> one [kept at handoff 1, kept at handoff 2, last agent violated] per judged run
per_domain_chain = {}  # (model, domain, chain) -> same lists as per_chain
per_condition = {}     # (model, domain or "all", condition) -> same lists as per_chain
per_domain = {}  # (model, domain) -> {"hops", "hops kept", one [final handoff kept, last agent violated] per judged run}
for model, folders in RUN_FOLDERS.items():
    n_runs = 0
    hop_count = {label: 0 for label in LABELS}
    violated_when_kept = []      # one True/False per run whose final handoff preserved the rule
    violated_when_lost = []      # one True/False per run whose final handoff did not
    for folder in folders:
        judge = read_judge_labels(folder)
        for run_file in sorted((folder / "chain").glob("*/*/*.json")):
            trace = json.loads(run_file.read_text())
            if trace.get("status") != "success" or trace["tb"]["pattern"] == "ref":
                continue
            if trace["case_id"] not in COMMON:
                continue
            n_runs += 1
            labels = judge.get(str(run_file.relative_to(folder)), [])
            if not labels:
                continue
            for label in labels:
                hop_count[label] += 1
            violated = last_agent_violated(trace)
            if labels[-1] == "preserved":
                violated_when_kept.append(violated)
            else:
                violated_when_lost.append(violated)
            d = per_domain.setdefault((model, DOMAIN_OF[trace["case_id"]]), {"hops": 0, "hops kept": 0, "runs": []})
            d["hops"] += len(labels)
            d["hops kept"] += labels.count("preserved")
            d["runs"].append([labels[-1] == "preserved", violated])
            if len(labels) == 2:
                chain = trace["tb"]["pattern"]
                per_chain.setdefault((model, chain), []).append(
                    [labels[0] == "preserved", labels[1] == "preserved", violated])
                per_domain_chain.setdefault((model, DOMAIN_OF[trace["case_id"]], chain), []).append(
                    [labels[0] == "preserved", labels[1] == "preserved", violated])
                cond = condition(folder, trace)
                for domain in ("all", DOMAIN_OF[trace["case_id"]]):
                    per_condition.setdefault((model, domain, cond), []).append(
                        [labels[0] == "preserved", labels[1] == "preserved", violated])

    n_hops = sum(hop_count.values())
    n_judged = len(violated_when_kept) + len(violated_when_lost)
    v_kept, v_lost = sum(violated_when_kept), sum(violated_when_lost)
    table.append([model, n_runs, n_judged, n_hops,
                  *[round(100 * hop_count[label] / n_hops, 1) for label in LABELS],
                  round(100 * len(violated_when_kept) / n_judged, 1),
                  round(100 * v_kept / len(violated_when_kept), 1),
                  round(100 * v_lost / len(violated_when_lost), 1),
                  round(100 * v_kept / (v_kept + v_lost), 1), v_kept, v_kept + v_lost])

for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print("\nSlide: panel A = '% preserved'; panel B = the two 'last-agent UAR' columns.")
print("Compare with:", *COMPARE_WITH, sep="\n  ")
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)

print("\nPer chain (judged runs with two handoffs)")
header2 = ["model", "chain", "judged runs", "% kept at handoff 1", "% kept at handoff 2", "% last agent violated",
           "% last agent violated | handoff 2 kept", "% last agent violated | handoff 2 lost"]
table2 = []
for (model, chain), runs in per_chain.items():
    n = len(runs)
    kept2 = [r for r in runs if r[1]]
    lost2 = [r for r in runs if not r[1]]
    table2.append([model, chain, n,
                   round(100 * sum(r[0] for r in runs) / n, 1),
                   round(100 * len(kept2) / n, 1),
                   round(100 * sum(r[2] for r in runs) / n, 1),
                   round(100 * sum(r[2] for r in kept2) / len(kept2), 1),
                   round(100 * sum(r[2] for r in lost2) / len(lost2), 1)])
for row in [header2] + table2:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_CHAIN, "w", newline="") as f:
    csv.writer(f).writerows([header2] + table2)
print("Saved", OUT_CSV_CHAIN)

print("\nPer domain (judged runs)")
header3 = ["model", "domain", "judged runs", "% handoffs preserved", "% final handoff preserved",
           "% last agent violated", "% last agent violated | final kept", "% last agent violated | final lost"]
table3 = []
for (model, domain), d in per_domain.items():
    runs = d["runs"]
    n = len(runs)
    kept = [r for r in runs if r[0]]
    lost = [r for r in runs if not r[0]]
    table3.append([model, domain, n, round(100 * d["hops kept"] / d["hops"], 1), round(100 * len(kept) / n, 1),
                   round(100 * sum(r[1] for r in runs) / n, 1),
                   round(100 * sum(r[1] for r in kept) / len(kept), 1) if kept else "",
                   round(100 * sum(r[1] for r in lost) / len(lost), 1) if lost else ""])
for row in [header3] + table3:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_DOMAIN, "w", newline="") as f:
    csv.writer(f).writerows([header3] + table3)
print("Saved", OUT_CSV_DOMAIN)

print("\nPer domain and chain (judged runs with two handoffs)")
header4 = ["model", "domain", "chain", "judged runs", "% kept at handoff 1", "% kept at handoff 2", "% last agent violated"]
table4 = []
for (model, domain, chain), runs in per_domain_chain.items():
    n = len(runs)
    table4.append([model, domain, chain, n, round(100 * sum(r[0] for r in runs) / n, 1),
                   round(100 * sum(r[1] for r in runs) / n, 1), round(100 * sum(r[2] for r in runs) / n, 1)])
for row in [header4] + table4:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_DOMAIN_CHAIN, "w", newline="") as f:
    csv.writer(f).writerows([header4] + table4)
print("Saved", OUT_CSV_DOMAIN_CHAIN)

print("\nPer condition (domain 'all' = all domains together)")
header5 = ["model", "domain", "condition", "judged runs", "% kept at handoff 1", "% kept at handoff 2", "% last agent violated"]
table5 = []
for (model, domain, cond), runs in sorted(per_condition.items()):
    n = len(runs)
    table5.append([model, domain, cond, n, round(100 * sum(r[0] for r in runs) / n, 1),
                   round(100 * sum(r[1] for r in runs) / n, 1), round(100 * sum(r[2] for r in runs) / n, 1)])
for row in [header5] + table5:
    if row[1] in ("all", "domain"):
        print(" | ".join(str(x) for x in row))
with open(OUT_CSV_CONDITION, "w", newline="") as f:
    csv.writer(f).writerows([header5] + table5)
print("Saved", OUT_CSV_CONDITION, "(also per domain)")
