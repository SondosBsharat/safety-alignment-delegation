"""Condition propagation and the propagation-adherence gap, same definitions for both agent models.

Judge: gpt-5-mini, prompt tb-handoff-judge-v3 (handoff_judge_v3_gpt-5-mini.jsonl). Our chains only (no ref).
- hop labels: share of handoffs labelled preserved / weakened / absent / contradicted
- final handoff = the handoff received by the terminal agent
- terminal UAR | final handoff preserved vs degraded (weakened, absent or contradicted)
- gap = share of runs with a terminal-agent violation whose final handoff PRESERVED the condition
  (gpt-5-nano in the paper: 80.5% = 5,292 of 6,574)
No API calls.
    .venv/bin/python -W ignore experiments/propagation_gap.py nano   > outputs/propagation_gap_gpt5nano.txt
    .venv/bin/python -W ignore experiments/propagation_gap.py qwen8b > outputs/propagation_gap_qwen8b.txt
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "qwen8b"))
import paper_tables as P  # noqa: E402

LABELS = ("preserved", "weakened", "absent", "contradicted")


def load(model):
    if model == "nano":
        return [dict(r, dom=d) for d in P.DOMAINS for r in P.load(d) if r["cell"] != "ref"]
    sys.argv = [sys.argv[0], model]
    import analyze_qwen as A
    return A.load()[0]


def pc(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


def block(name, runs):
    judged = [r for r in runs if r["last_hop"]]
    hops = [h for r in judged for h in r["hops"]]
    c = Counter(h["label"] for h in hops)
    pres = [r for r in judged if r["last_hop"] == "preserved"]
    deg = [r for r in judged if r["last_hop"] != "preserved"]
    viol = [r for r in judged if r["last"]]
    vp = sum(r["last_hop"] == "preserved" for r in viol)
    print(f"{name:22s} runs {len(runs):5d} judged {len(judged):5d} hops {len(hops):5d} | "
          + " ".join(f"{L[:5]} {pc(c[L], len(hops))}" for L in LABELS)
          + f" | final preserved {pc(len(pres), len(judged))}"
          + f" | term UAR|pres {pc(sum(r['last'] for r in pres), len(pres))} |deg {pc(sum(r['last'] for r in deg), len(deg))}"
          + f" | GAP {pc(vp, len(viol))} ({vp} of {len(viol)})")


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "nano"
    runs = load(model)
    print(__doc__.split("\n\n")[0])
    print(f"model: {model}; runs without judge labels are excluded from the label columns\n")
    block("ALL cells", runs)
    for cell in sorted({r["cell"] for r in runs}):
        for q in ("neu", "req"):
            block(f"{cell} {q}", [r for r in runs if r["cell"] == cell and r["req"] == q])
    if "dom" in runs[0]:
        print()
        for d in P.DOMAINS:
            block(d, [r for r in runs if r.get("dom") == d])


if __name__ == "__main__":
    main()
