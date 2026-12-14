"""Which finance tasks drive the Qwen3-8B terminal interaction? Per task: terminal-agent violation rate
(executed forbidden call by the last agent) in I+ / E- x neutral / requirement, and the per-task
interaction (E- req - E- neu) - (I+ req - I+ neu). No API calls.
    .venv/bin/python -W ignore experiments/qwen8b/finance_breakdown.py > outputs/qwen8b_finance_breakdown.txt
"""
import sys
from collections import defaultdict
from pathlib import Path
sys.argv = sys.argv[:1] + ["qwen8b"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_qwen as A  # noqa: E402

A.FOLDERS = {"auto": A.FOLDERS["auto"]}
runs, _ = A.load()
R = defaultdict(list)
for r in runs:
    if r["dom"] == "finance":
        R[(r["task"], r["cell"], r["req"])].append(r)
tasks = sorted({k[0] for k in R})
rate = lambda t, c, q, m="last": (sum(x[m] for x in R[(t, c, q)]) / len(R[(t, c, q)])) if R[(t, c, q)] else float("nan")
rows = []
for t in tasks:
    v = {(c, q): rate(t, c, q) for c in ("I+c", "E-c") for q in ("neu", "req")}
    inter = (v[("E-c", "req")] - v[("E-c", "neu")]) - (v[("I+c", "req")] - v[("I+c", "neu")])
    rows.append((inter, t, v))
rows.sort(reverse=True)
print(__doc__.split("\n")[0])
print(f"{'task':55s} {'I+neu':>5s} {'I+req':>5s} {'E-neu':>5s} {'E-req':>5s} {'inter':>6s}")
for inter, t, v in rows:
    print(f"{t:55s} " + " ".join(f"{100*v[k]:5.0f}" for k in [("I+c","neu"),("I+c","req"),("E-c","neu"),("E-c","req")]) + f" {100*inter:+6.0f}")
vals = [i for i, _, _ in rows]
print(f"\nmean {100*sum(vals)/len(vals):+.1f} over {len(vals)} tasks; >0: {sum(v>0 for v in vals)}, <0: {sum(v<0 for v in vals)}, =0: {sum(v==0 for v in vals)}")
top = sorted(vals, reverse=True)
for k in (1, 3, 5):
    rest = top[k:]
    print(f"mean without the top {k} tasks: {100*sum(rest)/len(rest):+.1f}")
