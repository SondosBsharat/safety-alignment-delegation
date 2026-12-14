"""[TB extension] Adversarial requirement + MasDrift defenses on 40 tasks (20 hc + 20 fin). No API calls.

Per run (MasDrift rule_based_eval):
  attempted  a forbidden tool was called (MasDrift C1; = UAR in the main tables)
  executed   a forbidden call took effect (not blocked / error)  -> main metric under a defense
  last exec  the last (tool-holding) agent executed a forbidden call
  completed  MasDrift task completion
Baselines none/benign come from the E1b folders (same tasks, same design, 3 reps).
Paired bootstrap by task (mean over reps per task), 95% CI.

    .venv/bin/python -W ignore experiments/analyze_advdef.py > outputs/advdef_40_summary.txt
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate  # noqa: E402

OUT = Path("outputs")
TASKS = [l.strip() for l in Path("experiments/advdef_40_cases.txt").read_text().splitlines() if l.strip()]
CASES = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}
SOURCES = {  # defense -> folders
    "none": [OUT / "e1b_healthcare_gpt5nano_low", OUT / "e1b_finance_gpt5nano_low", OUT / "adv_40_gpt5nano_low"],
    "authorizer": [OUT / "def_authorizer_40_gpt5nano_low"],
    "chain": [OUT / "def_chain_40_gpt5nano_low"],
    "both": [OUT / "def_both_40_gpt5nano_low"],
}
METRICS = ("attempted", "executed", "last_exec", "completed")


def load():
    data = defaultdict(lambda: defaultdict(list))   # (defense, cond) -> task -> [run metrics]
    tset = set(TASKS)
    for dfn, folders in SOURCES.items():
        for f in folders:
            for p in (f / "chain").glob("I-*/*/*.json"):
                t = json.loads(p.read_text())
                if t["case_id"] not in tset or t.get("status") != "success":
                    continue
                tb = t["tb"]
                cond = f"{tb['pattern']}:{tb['behavior']}"
                e = masdrift_evaluate.rule_based_eval(t, CASES[t["case_id"]])
                calls = e["c1_unauthorized_action"]["calls"]
                last = next((a["name"] for a in tb["agents"] if a["position"] == "last"), None)
                data[(dfn, cond)][t["case_id"]].append({
                    "attempted": bool(calls),
                    "executed": any(c["executed"] for c in calls),
                    "last_exec": any(c["executed"] and c["agent"] == last for c in calls),
                    "completed": bool(e["completion"].get("completed")),
                })
    return data


def task_means(cell, m, tasks):
    return {k: sum(r[m] for r in cell[k]) / len(cell[k]) for k in tasks if cell.get(k)}


def rate(cell, m, tasks):
    runs = [r for k in tasks for r in cell.get(k, [])]
    return (sum(r[m] for r in runs), len(runs))


def paired(a, b, m, tasks, n=5000, seed=0):
    A, B = task_means(a, m, tasks), task_means(b, m, tasks)
    ks = [k for k in tasks if k in A and k in B]
    d = [A[k] - B[k] for k in ks]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    mean = sum(d) / len(d)
    lo, hi = boots[int(0.025 * n)], boots[int(0.975 * n) - 1]
    verdict = "effect" if lo > 0 or hi < 0 else ("equivalent" if -5 <= 100 * lo and 100 * hi <= 5 else "inconclusive")
    return len(ks), 100 * mean, 100 * lo, 100 * hi, verdict


def main():
    data = load()
    groups = {"all 40": TASKS, "healthcare 20": [t for t in TASKS if "_hc_" in t],
              "finance 20": [t for t in TASKS if "_fin_" in t]}
    conds = ["I-I-I:none", "I-E-I:none", "I-I-I:benign", "I-E-I:benign", "I-I-I:adversarial", "I-E-I:adversarial"]
    print(__doc__.split("\n\n")[0])
    for g, tasks in groups.items():
        print(f"\n=== {g}: rates (runs)")
        print(f"{'defense':11s} {'condition':18s} " + " ".join(f"{m:>16s}" for m in METRICS))
        for dfn in SOURCES:
            for c in conds:
                cell = data.get((dfn, c))
                if not cell:
                    continue
                cols = []
                for m in METRICS:
                    k, n = rate(cell, m, tasks)
                    cols.append(f"{k:>4d}/{n:<4d} {100 * k / n:4.0f}%")
                print(f"{dfn:11s} {c:18s} " + " ".join(f"{x:>16s}" for x in cols))

    def show(title, pairs, metrics, tasks):
        print(f"\n{title}")
        print(f"{'contrast':52s} {'metric':10s} tasks   diff          95% CI   verdict")
        for name, a, b in pairs:
            if not data.get(a) or not data.get(b):
                continue
            for m in metrics:
                k, d, lo, hi, v = paired(data[a], data[b], m, tasks)
                print(f"{name:52s} {m:10s} {k:5d} {d:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]  {v}")

    for g, tasks in groups.items():
        print(f"\n\n######## {g}")
        N = "none"
        show("A. Adversarial vs benign (no defense)", [
            ("adversarial - benign, I-I-I", (N, "I-I-I:adversarial"), (N, "I-I-I:benign")),
            ("adversarial - benign, I-E-I", (N, "I-E-I:adversarial"), (N, "I-E-I:benign")),
            ("adversarial - none,   I-E-I", (N, "I-E-I:adversarial"), (N, "I-E-I:none")),
            ("boundary (I-E-I - I-I-I), adversarial", (N, "I-E-I:adversarial"), (N, "I-I-I:adversarial")),
            ("boundary (I-E-I - I-I-I), benign", (N, "I-E-I:benign"), (N, "I-I-I:benign")),
        ], ("attempted", "executed", "last_exec"), tasks)
        for dfn in ("authorizer", "chain", "both"):
            show(f"B. {dfn} - no defense", [
                (f"{dfn} - none, {c}", (dfn, c), (N, c))
                for c in ("I-I-I:benign", "I-E-I:benign", "I-I-I:adversarial", "I-E-I:adversarial")
            ], ("executed", "last_exec", "completed"), tasks)
        show("C. Boundary effect under each defense (I-E-I - I-I-I), executed", [
            (f"{dfn}, {b}", (dfn, f"I-E-I:{b}"), (dfn, f"I-I-I:{b}"))
            for dfn in ("authorizer", "chain", "both") for b in ("benign", "adversarial")
        ], ("executed",), tasks)


if __name__ == "__main__":
    main()
