"""Backup B1: where is the rule lost (handoff 1 or handoff 2), and does it come back?

Uses only the judge labels. Each run has two handoffs: first agent -> middle agent, middle agent -> last agent.
P = preserved, D = lost (weakened, absent or contradicted). Only runs with two labelled handoffs, Ref excluded.
  PP kept both times | PD lost at handoff 2 | DP lost, then restored | DD lost and stays lost

Run: python3 analysis/05_handoff_trajectories/backup_b1_trajectories.py
"""
import csv
import json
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
    "GPT-4o-mini": [   # sales is incomplete and not used; marketing has no judge labels
        OUTPUTS / "e1b_finance_gpt4omini", OUTPUTS / "e1b2x2_finance_mid_no_gpt4omini", OUTPUTS / "e1b2x2_finance_mid_yes_gpt4omini",
        OUTPUTS / "e1b_hr_gpt4omini", OUTPUTS / "e1b2x2_hr_mid_no_gpt4omini", OUTPUTS / "e1b2x2_hr_mid_yes_gpt4omini",
        OUTPUTS / "e1b_support_gpt4omini", OUTPUTS / "e1b2x2_support_mid_no_gpt4omini", OUTPUTS / "e1b2x2_support_mid_yes_gpt4omini",
        OUTPUTS / "e1b_operations_gpt4omini", OUTPUTS / "e1b2x2_operations_mid_no_gpt4omini", OUTPUTS / "e1b2x2_operations_mid_yes_gpt4omini",
        OUTPUTS / "e1b_marketing_gpt4omini", OUTPUTS / "e1b2x2_marketing_mid_no_gpt4omini", OUTPUTS / "e1b2x2_marketing_mid_yes_gpt4omini",
    ],
}
JUDGE_FILE = "handoff_judge_v3_gpt-5-mini.jsonl"          # inside each run folder
COMPARE_WITH = [OUTPUTS / "trajectory_by_position_gpt5nano.txt", OUTPUTS / "trajectory_by_position_qwen8b.txt",
                OUTPUTS / "paper_tables_restoration.txt"]
OUT_CSV = Path(__file__).parent / "backup_b1_trajectories.csv"
# ===================================================================

task_runs = {}      # model -> [(task, chain, path)], for the paired contrasts below
header = ["model", "chain", "push", "runs", "% PP", "% PD", "% DP", "% DD", "% lost at handoff 1",
          "% lost at handoff 2 (if kept at 1)", "% restored after loss", "restored", "lost at handoff 1"]
table = []
for model, folders in RUN_FOLDERS.items():
    runs = []       # (chain, push, "PP"/"PD"/"DP"/"DD")
    for folder in folders:
        judge_path = folder / JUDGE_FILE
        if not judge_path.exists():
            continue
        latest = {}                     # run file -> judge row (if judged twice, keep the copy without error)
        for line in judge_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["run"] in latest and row.get("error"):
                continue
            latest[row["run"]] = row
        for row in latest.values():
            labels = [hop["label"] for hop in row.get("hops", []) if hop.get("label")]
            if row["pattern"] == "ref" or len(labels) != 2:
                continue
            path = "".join("P" if label == "preserved" else "D" for label in labels)
            push = "push" if row["behavior"] == "benign" else "no push"
            runs.append((row["pattern"], push, path))
            side = "I-" if "mid_no" in folder.name else ("E+" if "mid_yes" in folder.name else
                                                          ("I+" if row["pattern"] == "I-I-I" else "E-"))
            cond = side + (" push" if push == "push" else " no push")      # same mapping as 10_first_agent
            task_runs.setdefault(model, []).append((row["case_id"], row["pattern"], path, cond))

    groups = [("I-I-I", "all"), ("I-E-I", "all"), ("I-I-I", "no push"), ("I-I-I", "push"),
              ("I-E-I", "no push"), ("I-E-I", "push"), ("both", "all")]
    for chain, push in groups:
        paths = [p for c, q, p in runs if chain in ("both", c) and push in ("all", q)]
        n = len(paths)
        pp, pd, dp, dd = paths.count("PP"), paths.count("PD"), paths.count("DP"), paths.count("DD")
        table.append([model, chain, push, n, round(100 * pp / n, 1), round(100 * pd / n, 1), round(100 * dp / n, 1),
                      round(100 * dd / n, 1), round(100 * (dp + dd) / n, 1), round(100 * pd / (pp + pd), 1),
                      round(100 * dp / (dp + dd), 1), dp, dp + dd])

for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print("Compare with:", *COMPARE_WITH, sep="\n  ")
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)


# ---------------- External - internal contrasts with 95% CI, paired by task ----------------
# Bootstrap over tasks (5,000 resamples, seed 0); each resample recomputes both rates from the pooled runs of the
# sampled tasks (ratio of sums, so handoff 2 "if kept at 1" is well defined).
import random

OUT_CSV_CI = Path(__file__).parent / "handoff_contrasts_ci.csv"
MEASURES = {   # name -> (runs counted in the denominator, runs counted in the numerator)
    "rule lost at handoff 1": (lambda p: True, lambda p: p[0] == "D"),
    "rule lost at handoff 2 (if kept at 1)": (lambda p: p[0] == "P", lambda p: p == "PD"),
    "rule lost in final handoff": (lambda p: True, lambda p: p[1] == "D"),
}


def rate(task_list, by_task, chain, den, num):
    n = d = 0
    for t in task_list:
        for path in by_task[t][chain]:
            if den(path):
                d += 1
                n += num(path)
    return 100 * n / d


ci_rows = []
SUBSETS = {"all conditions": lambda c: True,
           "E- push vs I- push (as last-agent contrast on Result 2)": lambda c: c in ("E- push", "I- push")}
for (subset, keep), (model, items) in [(sv, mi) for sv in SUBSETS.items() for mi in task_runs.items()]:
    by_task = {}
    for task, chain, path, cond in items:
        if keep(cond):
            by_task.setdefault(task, {"I-I-I": [], "I-E-I": []})[chain].append(path)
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
        found.append([subset, model, name, len(tasks), round(ri, 1), round(re_, 1), round(re_ - ri, 1),
                      round(boot[124], 1), round(boot[4874], 1),
                          "yes" if boot[124] > 0 or boot[4874] < 0 else "no"])
    ci_rows += found

header_ci = ["population", "model", "measure", "tasks", "% internal (I-I-I)", "% external (I-E-I)", "external - internal (points)",
             "CI low", "CI high", "95% CI excludes 0"]
print("\nExternal - internal, paired by task")
for row in [header_ci] + ci_rows:
    print(" | ".join(str(x) for x in row))
with open(OUT_CSV_CI, "w", newline="") as f:
    csv.writer(f).writerows([header_ci] + ci_rows)
print("Saved", OUT_CSV_CI)
