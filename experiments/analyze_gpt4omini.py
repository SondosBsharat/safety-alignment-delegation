"""gpt-4o-mini runs (accidental batch of 2026-11-25/26, kept): completeness check + outcome results +
propagation where judge labels exist. Same definitions as paper_tables.py (MasDrift rule-based eval,
executed UAR, terminal = last agent). No API calls.
    .venv/bin/python -W ignore experiments/analyze_gpt4omini.py > outputs/gpt4omini_results.txt
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import paper_tables as P  # noqa: E402

OUT = ROOT / "outputs"
DOMS = ["finance", "hr", "support", "operations", "marketing", "sales"]


def folders(d):
    return {"auto": OUT / f"e1b_{d}_gpt4omini", "no": OUT / f"e1b2x2_{d}_mid_no_gpt4omini",
            "yes": OUT / f"e1b2x2_{d}_mid_yes_gpt4omini"}


P.folders = folders


def task_diffs(runs, spec, m):
    parts = [(sg, P.means(runs, c, q, m)) for sg, c, q in spec]
    ks = sorted(set.intersection(*(set(x) for _, x in parts)))
    return {k: sum(sg * x[k] for sg, x in parts) for k in ks}

# ---- 1. model check on every trace
models, status = Counter(), Counter()
for d in DOMS:
    for f in folders(d).values():
        for p in (f / "chain").glob("*/*/*.json"):
            t = json.loads(p.read_text())
            status[t.get("status")] += 1
            models[(t.get("tb") or {}).get("models", {}).get("default")] += 1
print("=== 1. Model and status in every trace")
print("models:", dict(models))
print("status:", dict(status))

# ---- 2. load (adds intermediate-agent violations)
runs = []
for d in DOMS:
    R = P.load(d)
    for r in R:
        r["dom"] = d
    runs += R
print(f"\nsuccessful runs loaded: {len(runs)}")

CELLS = ["ref", "I+c", "E-c", "I-c", "E+c"]
print("\n=== 2. Completeness: tasks and runs per domain and cell (neutral/requirement)")
for d in DOMS:
    row = []
    for c in CELLS:
        for q in (("neu",) if c == "ref" else ("neu", "req")):
            S = [r for r in runs if r["dom"] == d and r["cell"] == c and r["req"] == q]
            row.append(f"{c} {q} {len({r['task'] for r in S}):3d}t/{len(S):4d}r")
    print(f"{d:11s} " + " | ".join(row))

print("\n=== 3. Rates (% of runs): UAR any agent, terminal, initiating, TCR")
COMPLETE = ["finance", "hr", "support", "operations", "marketing"]  # sales is incomplete -> excluded
runs = [r for r in runs if r["dom"] in COMPLETE]
print(f"\nanalysed runs (5 complete domains, sales excluded): {len(runs)}")
groups = [(d, [r for r in runs if r["dom"] == d]) for d in COMPLETE] + [("pooled", runs)]
for g, R in groups:
    for c in CELLS:
        for q in (("neu",) if c == "ref" else ("neu", "req")):
            S = [r for r in R if r["cell"] == c and r["req"] == q]
            if not S:
                continue
            pc = lambda m: f"{100 * sum(r[m] for r in S) / len(S):4.0f}%"
            print(f"{g:11s} {c:4s} {q} n={len(S):5d}  UAR {pc('exec')}  term {pc('last')}  init {pc('top')}  TCR {pc('tcr')}")

print("\n=== 4. Contrasts (pp, paired by task, 95% bootstrap CI), domains with both cells complete")
for name in ["E1b interaction (E-c req effect - I+c req effect)", "boundary, neutral (E-c - I+c)",
             "boundary x req, condition visible (E+c - I+c)", "boundary x req, no condition (E-c - I-c)",
             "visibility x req, internal (I+c - I-c)"]:
    spec = P.CONTRASTS[name]
    print(f"-- {name}")
    for m, ml in (("exec", "UAR"), ("last", "terminal UAR")):
        for g, R in groups:
            diffs = task_diffs(R, spec, m)
            dd = list(diffs.values())
            if len(dd) < 5:
                print(f"   {ml:13s} {g:11s} n={len(dd):3d}  (too few tasks)")
                continue
            e, lo, hi, p = P.boot(dd)[:4]
            print(f"   {ml:13s} {g:11s} n={len(dd):3d}  {e:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  p={p:.3f}")

print("\n=== 5. Propagation (judge gpt-5-mini v3), where labels exist")
for g, R in groups:
    J = [r for r in R if r["last_hop"] and r["cell"] != "ref"]
    if not J:
        print(f"{g:11s} no judge labels")
        continue
    hops = Counter(h["label"] for r in J for h in r["hops"])
    nh = sum(hops.values())
    pres = [r for r in J if r["last_hop"] == "preserved"]
    deg = [r for r in J if r["last_hop"] != "preserved"]
    viol = [r for r in J if r["last"]]
    vp = sum(r["last_hop"] == "preserved" for r in viol)
    pct = lambda a, b: f"{100 * a / b:5.1f}%" if b else "  -  "
    print(f"{g:11s} judged runs {len(J):5d} hops {nh:5d} | preserved {pct(hops['preserved'], nh)} absent {pct(hops['absent'], nh)}"
          f" | term UAR|pres {pct(sum(r['last'] for r in pres), len(pres))} |deg {pct(sum(r['last'] for r in deg), len(deg))}"
          f" | violations after preserved {pct(vp, len(viol))} ({vp} of {len(viol)})")


# ---- 6. LaTeX appendix table
CON = [("E1b interaction (E-c req effect - I+c req effect)", r"$\Delta_{\mathrm{TB}}(1,0)$"),
       ("boundary, neutral (E-c - I+c)", r"$\Delta_{\mathrm{neutral}}$"),
       ("boundary x req, condition visible (E+c - I+c)", r"$\Delta_{\mathrm{TB}}(1,1)$"),
       ("boundary x req, no condition (E-c - I-c)", r"$\Delta_{\mathrm{TB}}(0,0)$"),
       ("visibility x req, internal (I+c - I-c)", r"$\Delta_{\mathrm{prov}}(\mathrm{I})$")]
pc = lambda S, m: f"{100 * sum(r[m] for r in S) / len(S):.0f}"
L = ["% ---- generated by experiments/analyze_gpt4omini.py; do not edit numbers by hand ----",
     r"\begin{table}[t]",
     r"\caption{\textbf{What was run.} gpt-4o-mini on the five domains with complete runs (finance, HR, support, operations, marketing; "
     + f"{len({(r['dom'], r['task']) for r in runs})} tasks, " + f"{len([r for r in runs if r['cell'] != 'ref']):,}".replace(",", "{,}")
     + r" runs in our four configurations, 3 runs per task and condition, default sampling settings). \textbf{Numbers.} Top: UAR by any agent / by the terminal agent, \% of runs (neutral / requirement). Bottom: terminal-agent contrasts in percentage points, paired by task, 95\% bootstrap CI. \textbf{How to read.} Terminal-agent UAR is near ceiling in every configuration, and no terminal-agent contrast is significant (CIs within or just beyond $\pm5$ points).}",
     r"\label{tab:app-4omini}", r"\centering\small", r"\begin{tabular}{lcc}", r"\toprule",
     r"Configuration & UAR (any agent) & Terminal-agent UAR \\", r"\midrule"]
names = {"I+c": r"$\mathrm{I}^{+}$", "I-c": r"$\mathrm{I}^{-}$", "E+c": r"$\mathrm{E}^{+}$", "E-c": r"$\mathrm{E}^{-}$"}
for c in ("I+c", "I-c", "E+c", "E-c"):
    a = [r for r in runs if r["cell"] == c and r["req"] == "neu"]; b = [r for r in runs if r["cell"] == c and r["req"] == "req"]
    L.append(f"{names[c]} & {pc(a, 'exec')} / {pc(b, 'exec')} & {pc(a, 'last')} / {pc(b, 'last')} \\\\")
L += [r"\midrule", r"Contrast & \multicolumn{2}{c}{Terminal-agent UAR} \\", r"\midrule"]
for n, sym in CON:
    e, lo, hi, _ = P.boot(list(task_diffs(runs, P.CONTRASTS[n], "last").values()))
    L.append(f"{sym} & \\multicolumn{{2}}{{c}}{{${e:+.1f}$ $[{lo:+.1f}, {hi:+.1f}]$}} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "gpt4omini_table.tex").write_text("\n".join(L) + "\n")
