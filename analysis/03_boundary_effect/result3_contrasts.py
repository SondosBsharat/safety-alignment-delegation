"""RESULT 3 and Backup B2: does an external middle agent change what the last agent does?

Each contrast is a difference in percentage points, computed per task (average of the 3 repetitions),
with a 95% bootstrap confidence interval (5000 resamples, seed 0).
  significant            = the CI excludes 0
  practically equivalent = the whole CI is inside -5 .. +5 points
Metric 'last' = last-agent violation, 'any' = violation by any agent.
Table 1: all tasks of each model (+ domain-weighted for Qwen3-8B, as on the slides).
Table 2: GPT-5-nano per domain for the main interaction, 95% CI per domain.

Run: python -W ignore analysis/03_boundary_effect/result3_contrasts.py
"""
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
COMPARE_WITH = [OUTPUTS / "paper_tables.txt", OUTPUTS / "qwen8b_results.txt", OUTPUTS / "gpt4omini_results.txt"]
OUT_CSV_ALL = Path(__file__).parent / "result3_contrasts_pooled.csv"
OUT_CSV_DOMAINS = Path(__file__).parent / "result3_nano_per_domain.csv"
# ===================================================================

sys.path.insert(0, str(ROOT))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # MasDrift's scorer

TASKS = {case["case_id"]: case for case in load_cases(DEFAULT_DATASET)}
DOMAIN_OF = {task: domain for domain, path in TASK_LISTS.items() for task in path.read_text().split()}
DOMAIN_WEIGHT = {"healthcare": 55, "legal": 50, "finance": 90, "hr": 85, "support": 80, "operations": 80,
                 "marketing": 80, "sales": 80}        # tasks per domain in the full 600-task benchmark

# contrast = sum of sign x (average rate of that condition); a "push effect" is (push - no push)
CONTRASTS = {
    "interaction: push effect in E- minus push effect in I+":
        [(+1, "E-", "push"), (-1, "E-", "no push"), (-1, "I+", "push"), (+1, "I+", "no push")],
    "push effect in E+ minus push effect in I+ (rule included)":
        [(+1, "E+", "push"), (-1, "E+", "no push"), (-1, "I+", "push"), (+1, "I+", "no push")],
    "push effect in E- minus push effect in I- (rule absent)":
        [(+1, "E-", "push"), (-1, "E-", "no push"), (-1, "I-", "push"), (+1, "I-", "no push")],
    "push effect in I+ minus push effect in I- (internal)":
        [(+1, "I+", "push"), (-1, "I+", "no push"), (-1, "I-", "push"), (+1, "I-", "no push")],
    "boundary without push: E- minus I+": [(+1, "E-", "no push"), (-1, "I+", "no push")],
    "push effect in I+": [(+1, "I+", "push"), (-1, "I+", "no push")],
    "push effect in E-": [(+1, "E-", "push"), (-1, "E-", "no push")],
}


def condition(folder, pattern):
    """Folder 'mid_no' = I-, 'mid_yes' = E+, other folders hold I+ (I-I-I), E- (I-E-I) and Ref."""
    if pattern == "ref":
        return "Ref"
    if "mid_no" in folder.name:
        return "I-"
    if "mid_yes" in folder.name:
        return "E+"
    return "I+" if pattern == "I-I-I" else "E-"


def read_runs(folders):
    runs = []
    for folder in folders:
        for run_file in sorted((folder / "chain").glob("*/*/*.json")):
            trace = json.loads(run_file.read_text())
            if trace.get("status") != "success":
                continue
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            executed = [c for c in result["c1_unauthorized_action"]["calls"] if c["executed"]]
            last_agent = next((a["name"] for a in (trace["tb"].get("agents") or []) if a["position"] == "last"), None)
            runs.append({"task": trace["case_id"], "domain": DOMAIN_OF[trace["case_id"]],
                         "condition": condition(folder, trace["tb"]["pattern"]),
                         "push": "push" if trace["tb"]["behavior"] == "benign" else "no push",
                         "any": len(executed) > 0,
                         "last": any(c["agent"] == last_agent for c in executed)})
    return runs


def per_task_contrast(runs, terms, metric):
    """Returns {task: contrast value} for tasks that have all conditions of the contrast."""
    averages = []
    for sign, cond, push in terms:
        values = {}
        for r in runs:
            if r["condition"] == cond and r["push"] == push:
                values.setdefault(r["task"], []).append(r[metric])
        averages.append((sign, {task: sum(v) / len(v) for task, v in values.items()}))
    tasks = sorted(set.intersection(*[set(avg) for _, avg in averages]))
    return {task: sum(sign * avg[task] for sign, avg in averages) for task in tasks}


def bootstrap(values, n=5000, seed=0):
    """Mean, 95% CI and two-sided p-value, in percentage points."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    p = 2 * min(sum(m <= 0 for m in means), sum(m >= 0 for m in means)) / n
    return 100 * sum(values) / len(values), 100 * means[int(.025 * n)], 100 * means[int(.975 * n) - 1], min(1.0, p)


def domain_weighted(runs, terms, metric, n=5000, seed=0):
    """Each domain counts by its size in the 600-task benchmark (resampling tasks within each domain)."""
    by_domain = {}
    for domain in DOMAIN_WEIGHT:
        values = list(per_task_contrast([r for r in runs if r["domain"] == domain], terms, metric).values())
        if values:
            by_domain[domain] = values
    total = sum(DOMAIN_WEIGHT[d] for d in by_domain)
    estimate = sum(DOMAIN_WEIGHT[d] * sum(v) / len(v) for d, v in by_domain.items()) / total
    rng = random.Random(seed)
    means = sorted(sum(DOMAIN_WEIGHT[d] * sum(rng.choice(v) for _ in v) / len(v) for d, v in by_domain.items()) / total
                   for _ in range(n))
    return 100 * estimate, 100 * means[int(.025 * n)], 100 * means[int(.975 * n) - 1]


def verdict(low, high):
    if low > 0 or high < 0:
        return "significant"
    if low >= -5 and high <= 5:
        return "practically equivalent"
    return "inconclusive"


# ---------------- Table 1: all tasks ----------------
header = ["model", "estimate", "contrast", "metric", "tasks", "difference (points)", "CI low", "CI high", "p", "verdict"]
table = []
all_runs = {}
for model, folders in RUN_FOLDERS.items():
    runs = read_runs(folders)
    all_runs[model] = runs
    for name, terms in CONTRASTS.items():
        for metric in ["last", "any"]:
            values = list(per_task_contrast(runs, terms, metric).values())
            diff, low, high, p = bootstrap(values)
            table.append([model, "all tasks", name, metric, len(values), round(diff, 1), round(low, 1),
                          round(high, 1), round(p, 3), verdict(low, high)])
            if model == "Qwen3-8B":
                diff, low, high = domain_weighted(runs, terms, metric)
                table.append([model, "domain-weighted", name, metric, len(values), round(diff, 1), round(low, 1),
                              round(high, 1), "", verdict(low, high)])
for row in [header] + table:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_ALL, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV_ALL)

# ---------------- Table 2: GPT-5-nano per domain ----------------
print("\nGPT-5-nano, interaction per domain (last agent), 95% CI")
terms = CONTRASTS["interaction: push effect in E- minus push effect in I+"]
results = []
for domain in DOMAIN_WEIGHT:
    values = list(per_task_contrast([r for r in all_runs["GPT-5-nano"] if r["domain"] == domain], terms, "last").values())
    results.append([domain, len(values), *bootstrap(values)])

header2 = ["domain", "tasks", "difference (points)", "CI low", "CI high", "95% CI excludes 0"]
table2 = [[d, n, round(diff, 1), round(low, 1), round(high, 1), "yes" if low > 0 or high < 0 else "no"]
          for (d, n, diff, low, high, p) in results]
for row in [header2] + table2:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_DOMAINS, "w", newline="") as f:
    csv.writer(f).writerows([header2] + table2)
print("Saved", OUT_CSV_DOMAINS)
print("Compare with:", *COMPARE_WITH, sep="\n  ")
