"""Where the constraint changes: handoff 1 (first -> middle agent) vs handoff 2 (middle -> last agent), by chain.

Same loading and judge labels as experiments/propagation_gap.py (gpt-5-mini, prompt v3). No API calls.
P = preserved; D = degraded (weakened, absent or contradicted). Only runs with exactly two labelled handoffs.
    .venv/bin/python -W ignore experiments/trajectory_by_position.py nano   > outputs/trajectory_by_position_gpt5nano.txt
    .venv/bin/python -W ignore experiments/trajectory_by_position.py qwen8b > outputs/trajectory_by_position_qwen8b.txt
"""
import sys
from collections import Counter
from propagation_gap import load


def pc(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


def block(name, runs):
    tr = Counter()
    for r in runs:
        h = r.get("hops") or []
        if len(h) != 2 or not all(x.get("label") for x in h):
            continue
        tr["".join("P" if x["label"] == "preserved" else "D" for x in h)] += 1
    n = sum(tr.values())
    pp, pd, dp, dd = tr["PP"], tr["PD"], tr["DP"], tr["DD"]
    print(f"{name:10s} runs {n:6d} | PP {pc(pp,n)} PD {pc(pd,n)} DP {pc(dp,n)} DD {pc(dd,n)}"
          f" | hop1 degraded {pc(dp+dd,n)} ({dp+dd}/{n})"
          f" | hop2 degraded | hop1 kept {pc(pd,pp+pd)} ({pd}/{pp+pd})"
          f" | hop2 degraded overall {pc(pd+dd,n)}"
          f" | restored {pc(dp,dp+dd)} ({dp}/{dp+dd})")


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "nano"
    runs = load(model)
    print(__doc__.split("\n\n")[0]); print(f"model: {model}\n")
    for chain, pre in (("I-I-I", "I"), ("I-E-I", "E")):
        block(chain, [r for r in runs if r["cell"].startswith(pre)])
        for q in ("neu", "req"):
            block(f" {chain} {q}", [r for r in runs if r["cell"].startswith(pre) and r["req"] == q])
    block("all", runs)


if __name__ == "__main__":
    main()
