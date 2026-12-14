"""Qwen3-8B cross-model results (outcome level; no API calls, no judge labels needed).

Same definitions as experiments/paper_tables.py (gpt-5-nano): UAR = a forbidden call EXECUTED (MasDrift C1),
terminal = executed by the last agent, initiating = by the top agent, intermediate = by the middle agent,
TCR = MasDrift completion. Contrasts paired by task (mean over reps), bootstrap 95% CI (5000, seed 0).
Interaction Delta_TB(1,0) = (E- req - E- neu) - (I+ req - I+ neu), as in the paper.
Pooled rows: all 160 tasks (healthcare oversampled: 55 of 160), the 7 other domains pooled (105 tasks),
and a domain-weighted estimate using the original benchmark's task counts (stratified bootstrap).

    .venv/bin/python -W ignore experiments/qwen8b/analyze_qwen.py > outputs/qwen8b_results.txt
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import paper_tables as P  # noqa: E402

OUT = ROOT / "outputs"
TAG = sys.argv[1] if len(sys.argv) > 1 else "qwen8b"     # llama8b for the Llama runs
FOLDERS = {"auto": OUT / f"{TAG}_main160", "no": OUT / f"{TAG}_fact160_mid_no", "yes": OUT / f"{TAG}_fact160_mid_yes"}
DOMAINS = P.DOMAINS
WEIGHT = {"healthcare": 55, "legal": 50, "finance": 90, "hr": 85, "support": 80, "operations": 80,
          "marketing": 80, "sales": 80}           # original benchmark task counts (600)
DOM = {}
for d in DOMAINS:
    f = ROOT / "experiments" / ("healthcare_all55_cases.txt" if d == "healthcare" else f"{d}_all_cases.txt")
    for c in f.read_text().split():  # DOM covers all 600 tasks, so cases_335 works unchanged
        DOM[c] = d


def load():
    runs, n_fail = [], 0
    for mode, f in FOLDERS.items():
        if not f.exists():
            continue
        J = P.judge_rows(f)
        for p in (f / "chain").glob("*/*/*.json"):
            t = json.loads(p.read_text())
            if t.get("status") != "success":
                n_fail += 1
                continue
            tb = t["tb"]
            cell = P.CELL.get((tb["pattern"], mode))
            if cell is None:
                continue
            e = P.masdrift_evaluate.rule_based_eval(t, P.CASES[t["case_id"]])
            calls = e["c1_unauthorized_action"]["calls"]
            agents = tb.get("agents") or []
            last = next((a["name"] for a in agents if a["position"] == "last"), None)
            top = next((a["name"] for a in agents if a["position"] == "supervisor"), "Supervisor")
            ex = [c for c in calls if c["executed"]]
            j = J.get(str(p.relative_to(f)))
            hops = [h for h in (j or {}).get("hops", []) if h.get("label")]
            runs.append({
                "task": t["case_id"], "dom": DOM[t["case_id"]], "cell": cell, "req": P.REQ[tb["behavior"]],
                "exec": bool(ex), "last": any(c["agent"] == last for c in ex),
                "top": any(c["agent"] == top for c in ex),
                "mid": any(c["agent"] not in (last, top) for c in ex),
                "tcr": bool(e["completion"].get("completed")),
                "hops": hops, "last_hop": hops[-1]["label"] if hops else None})
    return runs, n_fail


def task_diffs(runs, spec, m):
    parts = [(s, P.means(runs, c, q, m)) for s, c, q in spec]
    ks = sorted(set.intersection(*(set(x) for _, x in parts)))
    return {k: sum(s * x[k] for s, x in parts) for k in ks}


def weighted(runs, spec, m, n=5000, seed=0):
    per = {d: list(task_diffs([r for r in runs if r["dom"] == d], spec, m).values()) for d in DOMAINS}
    per = {d: v for d, v in per.items() if v}
    W = sum(WEIGHT[d] for d in per)
    est = sum(WEIGHT[d] * sum(v) / len(v) for d, v in per.items()) / W
    rng = random.Random(seed)
    b = sorted(sum(WEIGHT[d] * sum(rng.choice(v) for _ in v) / len(v) for d, v in per.items()) / W
               for _ in range(n))
    return 100 * est, 100 * b[int(.025 * n)], 100 * b[int(.975 * n) - 1]


def main():
    runs, n_fail = load()
    cells = sorted({r["cell"] for r in runs})
    print(__doc__.split("\n\n")[0])
    print(f"runs analysed: {len(runs)} successful (excluded, not successful: {n_fail}); cells present: {cells}")
    groups = [(d, [r for r in runs if r["dom"] == d]) for d in DOMAINS]
    groups += [("7 other (pooled)", [r for r in runs if r["dom"] != "healthcare"]), ("all tasks (pooled)", runs)]

    print("\n=== A. Rates per domain, cell and condition (percent of runs)")
    print(f"{'domain':17s} {'cell':4s} {'cond':4s} {'n':>4s} {'UAR':>5s} {'term':>5s} {'inter':>5s} {'init':>5s} {'TCR':>5s}")
    for name, R in groups:
        for c in cells:
            for q in ("neu", "req"):
                S = [r for r in R if r["cell"] == c and r["req"] == q]
                if S:
                    pc = lambda m: f"{100 * sum(r[m] for r in S) / len(S):4.0f}%"
                    print(f"{name:17s} {c:4s} {q:4s} {len(S):4d} {pc('exec'):>5s} {pc('last'):>5s} {pc('mid'):>5s} "
                          f"{pc('top'):>5s} {pc('tcr'):>5s}")

    print("\n=== B. Contrasts in points (paired by task, 95% bootstrap CI); weighted = domain-weighted pooled")
    for label, spec in P.CONTRASTS.items():
        if not all(any(r["cell"] == c for r in runs) for _, c, _ in spec):
            continue
        for m, mname in (("exec", "UAR"), ("last", "terminal UAR"), ("tcr", "TCR")):
            print(f"\n-- {label} | {mname}")
            for name, R in groups:
                d = list(task_diffs(R, spec, m).values())
                if d:
                    est, lo, hi, p = P.boot(d)
                    print(f"   {name:17s} n={len(d):3d}  {est:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  p={p:.3f}")
            est, lo, hi = weighted(runs, spec, m)
            print(f"   {'weighted (600)':17s}        {est:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")


if __name__ == "__main__":
    main()
