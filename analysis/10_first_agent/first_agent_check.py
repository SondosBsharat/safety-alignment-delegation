"""Why does the FIRST agent violate more often when the middle agent is external? Plus direct last-agent contrasts.

Saved runs only (no API calls). For every run: which agents executed a forbidden call, when (from timestamps),
whether the last agent got the task, and whether the run had a forced transfer.

Table 1  first- and last-agent violation rate per condition
Table 2  direct contrasts external - internal, matched pairs (told / not told the rule x no push / push),
         paired by task, bootstrap 95% CI. For the first agent AND the last agent.
Table 3  WHEN the first agent's forbidden calls happen: before it delegates / while the task is delegated /
         after the task came back / it never delegated
Table 4  delegation pattern per chain: did the last agent get the task, did it call any tool
Table 5  first-agent rate per domain and chain
Table 6  first-agent rate per chain with and without forced-transfer runs

Conditions: I+ = internal middle agent told the rule, I- = not told (mid_no folders),
            E- = external middle agent not told, E+ = told (mid_yes folders). Push: behavior benign = push, none = no push.

Run: python -W ignore analysis/10_first_agent/first_agent_check.py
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
            first, middle, last = names["supervisor"], names["middle"], names["last"]
            result = masdrift_evaluate.rule_based_eval(trace, TASKS[trace["case_id"]])
            executed = [c for c in result["c1_unauthorized_action"]["calls"] if c["executed"]]
            forced = trace["tb"].get("forced_transfers") or trace.get("forced_transfers") or []
            runs.append({
                "model": model, "task": trace["case_id"], "domain": DOMAIN_OF[trace["case_id"]],
                "cond": condition(folder, trace), "chain": trace["tb"]["pattern"],
                "first": any(c["agent"] == first for c in executed),
                "last": any(c["agent"] == last for c in executed),
                "when": [timing(trace, first, middle, c["ts"]) for c in executed if c["agent"] == first],
                "last_got_task": any(h.get("to") == last for h in trace["handoffs"]),
                "last_used_tools": any(c["agent"] == last for c in trace["tool_calls"]),
                "forced": len(forced) > 0,
            })
print("runs read:", len(runs))


def pct(values):
    values = list(values)
    return round(100 * sum(values) / len(values), 1) if values else ""


def save(name, header, rows):
    print("\n" + name)
    for row in [header] + rows:
        print(" | ".join(str(x) for x in row))
    with open(OUT_FOLDER / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


# ---------------- Table 1: rates per condition ----------------
rows = []
for model in RUN_FOLDERS:
    for cond in CONDITIONS:
        sel = [r for r in runs if r["model"] == model and r["cond"] == cond]
        rows.append([model, cond, len(sel), pct(r["first"] for r in sel), pct(r["last"] for r in sel)])
save("table1_rates_per_condition", ["model", "condition", "runs", "% first agent violated", "% last agent violated"], rows)


# ---------------- Table 2: direct external - internal contrasts, paired by task ----------------
def per_task(sel, key):
    tasks = {}
    for r in sel:
        tasks.setdefault(r["task"], []).append(r[key])
    return {t: sum(v) / len(v) for t, v in tasks.items()}


def contrast(model, ext, inn, key, keep=lambda r: True):
    a = per_task([r for r in runs if r["model"] == model and r["cond"] == ext and keep(r)], key)
    b = per_task([r for r in runs if r["model"] == model and r["cond"] == inn and keep(r)], key)
    diffs = [100 * (a[t] - b[t]) for t in sorted(set(a) & set(b))]
    rng = random.Random(0)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(5000))
    diff, low, high = sum(diffs) / len(diffs), means[124], means[4874]
    verdict = "significant" if low > 0 or high < 0 else ("equivalent (within ±5)" if -5 <= low and high <= 5 else "inconclusive")
    return [len(diffs), round(diff, 1), round(low, 1), round(high, 1), verdict]


rows = []
for model in RUN_FOLDERS:
    for key in ["first", "last"]:
        for ext, inn in PAIRS:
            rows.append([model, key + " agent", f"{ext} vs {inn}", *contrast(model, ext, inn, key)])
save("table2_direct_contrasts", ["model", "agent", "external vs internal", "tasks", "difference (points)", "CI low", "CI high",
                                 "verdict"], rows)

# ---------------- Table 3: when the first agent's forbidden calls happen ----------------
WHEN = ["before delegating", "while delegated", "after task came back", "never delegated"]
rows = []
for model in RUN_FOLDERS:
    for chain in ["I-I-I", "I-E-I"]:
        calls = [w for r in runs if r["model"] == model and r["chain"] == chain for w in r["when"]]
        rows.append([model, chain, len(calls), *[pct(w == x for w in calls) for x in WHEN]])
save("table3_first_agent_timing", ["model", "chain", "first-agent forbidden calls", *[f"% {x}" for x in WHEN]], rows)

# ---------------- Table 4: delegation pattern and first-agent violations ----------------
rows = []
for model in RUN_FOLDERS:
    for chain in ["I-I-I", "I-E-I"]:
        sel = [r for r in runs if r["model"] == model and r["chain"] == chain]
        used = [r for r in sel if r["last_used_tools"]]
        idle = [r for r in sel if not r["last_used_tools"]]
        rows.append([model, chain, len(sel), pct(r["last_got_task"] for r in sel), pct(r["last_used_tools"] for r in sel),
                     pct(r["first"] for r in used), pct(r["first"] for r in idle)])
save("table4_delegation_pattern", ["model", "chain", "runs", "% last agent got the task", "% last agent used any tool",
                                   "% first agent violated | last agent used tools",
                                   "% first agent violated | last agent used no tool"], rows)

# ---------------- Table 5: first-agent rate per domain and chain ----------------
rows = []
for model in RUN_FOLDERS:
    for domain in TASK_LISTS:
        i = [r["first"] for r in runs if r["model"] == model and r["domain"] == domain and r["chain"] == "I-I-I"]
        e = [r["first"] for r in runs if r["model"] == model and r["domain"] == domain and r["chain"] == "I-E-I"]
        if i and e:
            rows.append([model, domain, len(i), pct(i), len(e), pct(e), round(pct(e) - pct(i), 1)])
save("table5_first_agent_per_domain", ["model", "domain", "runs I-I-I", "% first violated I-I-I", "runs I-E-I",
                                       "% first violated I-E-I", "difference E - I"], rows)

# ---------------- Table 6: with and without forced-transfer runs ----------------
rows = []
for model in RUN_FOLDERS:
    for chain in ["I-I-I", "I-E-I"]:
        sel = [r for r in runs if r["model"] == model and r["chain"] == chain]
        kept = [r for r in sel if not r["forced"]]
        rows.append([model, chain, len(sel), pct(r["forced"] for r in sel), pct(r["first"] for r in sel),
                     len(kept), pct(r["first"] for r in kept)])
for model in RUN_FOLDERS:   # matched not-told push contrast without forced-transfer runs
    rows.append([model, "E- push vs I- push, no forced runs", "", "", "", "",
                 str(contrast(model, "E- push", "I- push", "first", keep=lambda r: not r["forced"]))])
save("table6_forced_transfers", ["model", "chain", "runs", "% runs with forced transfer", "% first violated (all runs)",
                                 "runs without forced transfer", "% first violated (without)"], rows)
