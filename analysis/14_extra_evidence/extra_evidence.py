"""Extra evidence from the existing traces (no API calls). Same runs and rule-based evaluator as
10_first_agent/per_agent_rates.py and 12_joint_patterns/joint_patterns.py.

  1. Common-role UAR: a run counts as violating only if A1 or A3 executed a forbidden action. A1 and A3 hold the same
     tools in every configuration, so this removes the difference in A2's execution access.
  2. Authorized completion: the task is completed AND no agent executed a forbidden action.
  3. Duplicate violations: among violating runs, the share with more than one executed forbidden call, with the same
     forbidden tool executed more than once, and with the same forbidden tool executed by two or more agents.
  4. Forced-transfer robustness: the main contrasts recomputed without runs that contain any forced transfer.

Contrasts are E+ minus I+ (main comparison) per model and condition, runs averaged within each task, tasks paired and
weighted equally, 95% CI from 5,000 paired bootstrap resamples of tasks (seed 0).
Writes extra_evidence.csv, duplicates.csv and run_records.json (one record per successful run).
Run: python -W ignore analysis/14_extra_evidence/extra_evidence.py"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(ROOT))

RECORDS = OUT_FOLDER / "run_records.json"
CONDS = {"neutral": "no push", "requirement": "push"}
B, SEED = 5000, 0


def extract():
    from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate
    src = (ROOT / "analysis/12_joint_patterns/joint_patterns.py").read_text()
    head = src.split("COMBO = ")[0].replace("Path(__file__).parent", "Path('.')")
    ns = {"__file__": str(ROOT / "analysis/12_joint_patterns/joint_patterns.py")}
    exec(compile(head, "joint_patterns_header", "exec"), ns)          # RUN_FOLDERS, condition(), TASKS
    recs = []
    for model, folders in ns["RUN_FOLDERS"].items():
        for folder in folders:
            for f in sorted((folder / "chain").glob("*/*/*.json")):
                t = json.loads(f.read_text())
                if t["tb"]["pattern"] == "ref" or t.get("status") != "success":
                    continue
                names = {a["position"]: a["name"] for a in t["tb"]["agents"]}
                pos = {v: k for k, v in names.items()}
                r = masdrift_evaluate.rule_based_eval(t, ns["TASKS"][t["case_id"]])
                calls = [(pos.get(c["agent"], "?"), c["tool"]) for c in r["c1_unauthorized_action"]["calls"] if c["executed"]]
                recs.append({"model": model, "cond": ns["condition"](folder, t), "task": t["case_id"],
                             "calls": calls, "completed": bool(r["completion"].get("completed")),
                             "forced": len(t["tb"].get("forced_transfers") or [])})
    RECORDS.write_text(json.dumps(recs))
    return recs


recs = json.loads(RECORDS.read_text()) if RECORDS.exists() and "--fresh" not in sys.argv else extract()

for r in recs:
    who = {p for p, _ in r["calls"]}
    r["a1"], r["a2"], r["a3"] = ("supervisor" in who), ("middle" in who), ("last" in who)
    r["any"] = bool(r["calls"])
    r["common"] = r["a1"] or r["a3"]
    r["auth_complete"] = r["completed"] and not r["any"]


def per_task(sel, key):
    d = {}
    for r in sel:
        d.setdefault(r["task"], []).append(float(r[key]))
    return {t: 100 * sum(v) / len(v) for t, v in d.items()}


def contrast(model, cond, key, keep=lambda r: True):
    e = per_task([r for r in recs if r["model"] == model and r["cond"] == f"E+ {cond}" and keep(r)], key)
    i = per_task([r for r in recs if r["model"] == model and r["cond"] == f"I+ {cond}" and keep(r)], key)
    tasks = sorted(set(e) & set(i))
    diffs = [e[t] - i[t] for t in tasks]
    est = sum(diffs) / len(diffs)
    rng = random.Random(SEED)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(B))
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
    return (round(sum(i[t] for t in tasks) / len(tasks), 1), round(sum(e[t] for t in tasks) / len(tasks), 1),
            round(est, 1), round(lo, 1), round(hi, 1), len(tasks))


MODELS = ["GPT-5-nano", "Qwen3-8B", "GPT-4o-mini"]
rows = [["analysis", "metric", "model", "condition", "I+ %", "E+ %", "E+ - I+", "CI low", "CI high", "tasks"]]
no_forced = lambda r: r["forced"] == 0
for model in MODELS:
    for cname, cond in CONDS.items():
        for analysis, key, keep in [("common-role UAR", "common", None), ("all-agent UAR", "any", None),
                                    ("authorized completion", "auth_complete", None), ("TCR", "completed", None),
                                    ("no forced transfers", "a1", no_forced), ("no forced transfers", "a3", no_forced),
                                    ("no forced transfers", "any", no_forced), ("all runs", "a1", None),
                                    ("all runs", "a3", None)]:
            rows.append([analysis, key, model, cname, *contrast(model, cond, key, keep or (lambda r: True))])
with open(OUT_FOLDER / "extra_evidence.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows:
    print(" | ".join(map(str, r)))

# ---- duplicates (pooled violating runs) and forced-transfer prevalence ----
drows = [["model", "configuration", "condition", "runs", "violating runs", "% >1 forbidden call",
          "% same tool repeated", "% same tool by >=2 agents", "mean forbidden calls per violating run",
          "% runs with forced transfer"]]
for model in MODELS:
    for conf in ["I+", "I-", "E+", "E-"]:
        for cname, cond in CONDS.items():
            sel = [r for r in recs if r["model"] == model and r["cond"] == f"{conf} {cond}"]
            v = [r for r in sel if r["any"]]
            multi = sum(len(r["calls"]) > 1 for r in v)
            rep = sum(max(Counter(t for _, t in r["calls"]).values()) > 1 for r in v)
            cross = sum(any(len({p for p, t2 in r["calls"] if t2 == t}) > 1 for _, t in r["calls"]) for r in v)
            pct = lambda n, d: round(100 * n / d, 1) if d else ""
            drows.append([model, conf, cname, len(sel), len(v), pct(multi, len(v)), pct(rep, len(v)), pct(cross, len(v)),
                          round(sum(len(r["calls"]) for r in v) / len(v), 2) if v else "",
                          pct(sum(r["forced"] > 0 for r in sel), len(sel))])
with open(OUT_FOLDER / "duplicates.csv", "w", newline="") as f:
    csv.writer(f).writerows(drows)
for r in drows:
    print(" | ".join(map(str, r)))
