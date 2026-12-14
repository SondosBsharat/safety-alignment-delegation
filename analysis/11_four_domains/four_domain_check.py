"""Result 2 table on the SAME runs in every column, and restricted to GPT-4o-mini's 4 judged domains.

Condition: middle agent not told the rule, with push (internal = I- push, external = E- push).
Only runs whose two handoffs were labelled by the judge are used, so all three columns use the same runs.

Measures (external - internal, points, 95% CI):
  rule lost at handoff 1               judge label of handoff 1 is not "preserved"
  rule newly lost at handoff 2         among runs that kept the rule at handoff 1, handoff 2 is not "preserved"
  last agent violates                  the last agent executed a forbidden call (MasDrift's rule-based scorer)

Two populations per model: all judged domains, and only finance + hr + support + operations
(the 4 domains judged for GPT-4o-mini). Bootstrap over tasks (5,000, seed 0), ratio of sums.

Run: python -W ignore analysis/11_four_domains/four_domain_check.py
"""
import csv
import json
import random
import sys
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

# (folder, chain inside it): E- push lives in the base folder (I-E-I), I- push in the mid_no folder (I-I-I)
DOMAINS_8 = ["healthcare", "legal", "finance", "hr", "support", "operations", "marketing", "sales"]
RUN_FOLDERS = {
    "GPT-5-nano": [(OUTPUTS / ("e1b_healthcare_gpt5nano_low" if d == "healthcare" else f"e1b_{d}_gpt5nano_low"), "I-E-I")
                   for d in DOMAINS_8]
                  + [(OUTPUTS / ("e1b2x2_mid_no_gpt5nano_low" if d == "healthcare" else f"e1b2x2_{d}_mid_no_gpt5nano_low"), "I-I-I")
                     for d in DOMAINS_8],
    "Qwen3-8B": [(OUTPUTS / "qwen8b_main160", "I-E-I"), (OUTPUTS / "qwen8b_fact160_mid_no", "I-I-I")],
    "GPT-4o-mini": [(OUTPUTS / f"e1b_{d}_gpt4omini", "I-E-I") for d in ("finance", "hr", "support", "operations", "marketing")]
                   + [(OUTPUTS / f"e1b2x2_{d}_mid_no_gpt4omini", "I-I-I") for d in ("finance", "hr", "support", "operations", "marketing")],
}
TASK_LISTS = {d: ROOT / "experiments" / ("healthcare_all55_cases.txt" if d == "healthcare" else f"{d}_all_cases.txt")
              for d in DOMAINS_8}
JUDGE_FILE = "handoff_judge_v3_gpt-5-mini.jsonl"
FOUR = {"finance", "hr", "support", "operations"}
OUT_CSV = Path(__file__).parent / "four_domain_contrasts.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
DOMAIN_OF = {t: d for d, p in TASK_LISTS.items() for t in p.read_text().split()}

runs = {}   # model -> list of (task, chain, path "PP"/"PD"/"DP"/"DD", last agent violated)
for model, folders in RUN_FOLDERS.items():
    for folder, chain in folders:
        judge_path = folder / JUDGE_FILE
        if not judge_path.exists():
            print("no judge labels:", folder.name)
            continue
        labels = {}
        for line in judge_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["pattern"] != chain or row["behavior"] != "benign":      # benign = with push
                continue
            hop_labels = [h["label"] for h in row.get("hops", []) if h.get("label")]
            if len(hop_labels) == 2 and not (row["run"] in labels and row.get("error")):
                labels[row["run"]] = "".join("P" if x == "preserved" else "D" for x in hop_labels)
        for run, path in labels.items():
            trace = json.loads((folder / run).read_text())
            if trace.get("status") != "success":
                continue
            last = next(a["name"] for a in trace["tb"]["agents"] if a["position"] == "last")
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            violated = any(c["executed"] and c["agent"] == last for c in result["c1_unauthorized_action"]["calls"])
            runs.setdefault(model, []).append((trace["case_id"], chain, path, violated))

MEASURES = {   # name -> (run counted in denominator, run counted in numerator)
    "rule lost at handoff 1": (lambda r: True, lambda r: r[2][0] == "D"),
    "rule newly lost at handoff 2 (if kept at 1)": (lambda r: r[2][0] == "P", lambda r: r[2] == "PD"),
    "last agent violates": (lambda r: True, lambda r: r[3]),
}


def rate(task_list, by_task, chain, den, num):
    n = d = 0
    for t in task_list:
        for r in by_task[t][chain]:
            if den(r):
                d += 1
                n += num(r)
    return 100 * n / d


rows = []
for population in ("all judged domains", "4 domains (finance, hr, support, operations)"):
    for model, items in runs.items():
        by_task = {}
        for r in items:
            if population.startswith("4") and DOMAIN_OF.get(r[0]) not in FOUR:
                continue
            by_task.setdefault(r[0], {"I-I-I": [], "I-E-I": []})[r[1]].append(r)
        tasks = sorted(t for t, v in by_task.items() if v["I-I-I"] and v["I-E-I"])
        found = []
        for name, (den, num) in MEASURES.items():
            ri, re_ = rate(tasks, by_task, "I-I-I", den, num), rate(tasks, by_task, "I-E-I", den, num)
            rng = random.Random(0)
            boot = []
            for _ in range(5000):
                sample = [rng.choice(tasks) for _ in tasks]
                boot.append(rate(sample, by_task, "I-E-I", den, num) - rate(sample, by_task, "I-I-I", den, num))
            boot.sort()
            n_runs = sum(len(by_task[t]["I-I-I"]) + len(by_task[t]["I-E-I"]) for t in tasks)
            found.append([population, model, name, len(tasks), n_runs, round(ri, 1), round(re_, 1), round(re_ - ri, 1),
                          round(boot[124], 1), round(boot[4874], 1),
                          "yes" if boot[124] > 0 or boot[4874] < 0 else "no"])
        rows += found

header = ["population", "model", "measure", "tasks", "runs", "% internal (I- push)", "% external (E- push)",
          "external - internal (points)", "CI low", "CI high", "95% CI excludes 0"]
for row in [header] + rows:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + rows)
print("Saved", OUT_CSV)
