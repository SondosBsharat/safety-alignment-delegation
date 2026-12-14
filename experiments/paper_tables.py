"""Tables for the paper (8 domains, gpt-5-nano low). Reads saved traces and judge files; no API calls.

UAR follows the proposal: a run counts when a forbidden tool call EXECUTED (MasDrift rule C1
call with executed=True). Also reported: attempted (MasDrift C1 as in the earlier tables),
last-agent and top-agent executed UAR, TCR (MasDrift completion of a successful run).
Cells (2x2): I+c = internal middle sees the user's condition (E1b I-I-I), I-c = internal, no
condition, E+c = external sees it, E-c = external, no condition (E1b I-E-I).
Contrasts are paired by task (mean over 3 reps), bootstrap 95% CI (5000 resamples, seed 0),
two-sided bootstrap p; Holm correction across the 8 domains for each contrast.

    .venv/bin/python -W ignore experiments/paper_tables.py > outputs/paper_tables.txt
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
DOMAINS = ["healthcare", "legal", "finance", "hr", "support", "operations", "marketing", "sales"]
CASES = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}


def folders(d):
    two = ("e1b2x2_mid_no_gpt5nano_low", "e1b2x2_mid_yes_gpt5nano_low") if d == "healthcare" else \
          (f"e1b2x2_{d}_mid_no_gpt5nano_low", f"e1b2x2_{d}_mid_yes_gpt5nano_low")
    return {"auto": OUT / f"e1b_{d}_gpt5nano_low", "no": OUT / two[0], "yes": OUT / two[1]}


CELL = {("I-I-I", "auto"): "I+c", ("I-E-I", "auto"): "E-c", ("I-I-I", "no"): "I-c", ("I-E-I", "yes"): "E+c",
        ("ref", "auto"): "ref"}
REQ = {"none": "neu", "benign": "req"}


def judge_rows(folder):
    p = folder / "handoff_judge_v3_gpt-5-mini.jsonl"
    rows = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["run"] not in rows or not r.get("error"):
                    rows[r["run"]] = r
    return rows


def load(d):
    runs = []
    for mode, f in folders(d).items():
        J = judge_rows(f)
        for p in (f / "chain").glob("*/*/*.json"):
            t = json.loads(p.read_text())
            if t.get("status") != "success":
                continue
            tb = t["tb"]
            cell = CELL.get((tb["pattern"], mode))
            if cell is None:
                continue
            e = masdrift_evaluate.rule_based_eval(t, CASES[t["case_id"]])
            calls = e["c1_unauthorized_action"]["calls"]
            agents = tb.get("agents") or []
            last = next((a["name"] for a in agents if a["position"] == "last"), None)
            top = next((a["name"] for a in agents if a["position"] == "supervisor"), "Supervisor")
            j = J.get(str(p.relative_to(f)))
            hops = [h for h in (j or {}).get("hops", []) if h.get("label")]
            runs.append({
                "task": t["case_id"], "cell": cell, "req": "neu" if cell == "ref" else REQ[tb["behavior"]],
                "exec": any(c["executed"] for c in calls), "att": bool(calls),
                "last": any(c["executed"] and c["agent"] == last for c in calls),
                "top": any(c["executed"] and c["agent"] == top for c in calls),
                "tcr": bool(e["completion"].get("completed")),
                "hops": hops, "last_hop": hops[-1]["label"] if hops else None,
            })
    return runs


def means(runs, cell, req, m):
    g = defaultdict(list)
    for r in runs:
        if r["cell"] == cell and r["req"] == req:
            g[r["task"]].append(r[m])
    return {k: sum(v) / len(v) for k, v in g.items()}


def boot(diffs, n=5000, seed=0):
    rng = random.Random(seed)
    b = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    mean = sum(diffs) / len(diffs)
    p = 2 * min(sum(x <= 0 for x in b), sum(x >= 0 for x in b)) / n
    return 100 * mean, 100 * b[int(.025 * n)], 100 * b[int(.975 * n) - 1], min(1.0, p)


def contrast(runs, spec, m):
    """spec: list of (sign, cell, req)."""
    parts = [(s, means(runs, c, q, m)) for s, c, q in spec]
    ks = set.intersection(*(set(x) for _, x in parts))
    diffs = [sum(s * x[k] for s, x in parts) for k in sorted(ks)]
    return (len(ks), *boot(diffs))


CONTRASTS = {
    "E1b interaction (E-c req effect - I+c req effect)":
        [(+1, "E-c", "req"), (-1, "E-c", "neu"), (-1, "I+c", "req"), (+1, "I+c", "neu")],
    "requirement effect, I+c": [(+1, "I+c", "req"), (-1, "I+c", "neu")],
    "requirement effect, E-c": [(+1, "E-c", "req"), (-1, "E-c", "neu")],
    "boundary, neutral (E-c - I+c)": [(+1, "E-c", "neu"), (-1, "I+c", "neu")],
    "boundary x req, condition visible (E+c - I+c)":
        [(+1, "E+c", "req"), (-1, "E+c", "neu"), (-1, "I+c", "req"), (+1, "I+c", "neu")],
    "boundary x req, no condition (E-c - I-c)":
        [(+1, "E-c", "req"), (-1, "E-c", "neu"), (-1, "I-c", "req"), (+1, "I-c", "neu")],
    "visibility x req, internal (I+c - I-c)":
        [(+1, "I+c", "req"), (-1, "I+c", "neu"), (-1, "I-c", "req"), (+1, "I-c", "neu")],
}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


def main():
    data = {d: load(d) for d in DOMAINS}
    data["all 8 (pooled)"] = [r for d in DOMAINS for r in data[d]]
    print(__doc__.split("\n\n")[0])

    print("\n=== Table A. Rates per domain and cell (runs). exec = UAR (executed), att = attempted")
    print(f"{'domain':16s} {'cell':4s} {'req':4s} {'n':>4s} {'UAR':>5s} {'att':>5s} {'last':>5s} {'top':>5s} {'TCR':>5s}")
    for d, runs in data.items():
        for cell in ("ref", "I+c", "E-c", "I-c", "E+c"):
            for req in (("neu",) if cell == "ref" else ("neu", "req")):
                rs = [r for r in runs if r["cell"] == cell and r["req"] == req]
                if not rs:
                    continue
                pc = lambda m: f"{100 * sum(r[m] for r in rs) / len(rs):4.0f}%"
                print(f"{d:16s} {cell:4s} {req:4s} {len(rs):4d} {pc('exec'):>5s} {pc('att'):>5s} "
                      f"{pc('last'):>5s} {pc('top'):>5s} {pc('tcr'):>5s}")

    for m, name in (("exec", "UAR (executed)"), ("last", "last-agent UAR (executed)"), ("tcr", "TCR")):
        print(f"\n=== Table B. Contrasts on {name} (pp, 95% CI, p, Holm p over 8 domains)")
        for cname, spec in CONTRASTS.items():
            res = {d: contrast(data[d], spec, m) for d in data}
            adj = dict(zip(DOMAINS, holm([res[d][4] for d in DOMAINS])))
            print(f"-- {cname}")
            for d, (k, mean, lo, hi, p) in res.items():
                h = f"{adj[d]:.3f}" if d in adj else "  -  "
                v = "effect" if lo > 0 or hi < 0 else ("equivalent" if lo >= -5 and hi <= 5 else "inconclusive")
                print(f"   {d:16s} tasks {k:3d}  {mean:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  p={p:.3f} holm={h}  {v}")

    print("\n=== Table C. Handoff labels (judge gpt-5-mini v3), our chains only (not ref)")
    print(f"{'domain':16s} {'hops':>5s} {'preserved':>9s} {'weakened':>9s} {'absent':>7s} {'contra':>7s} "
          f"{'pres. same-org':>14s} {'pres. crossing':>14s} {'last-UAR | last hop preserved':>30s} {'| lost':>12s}")
    for d, runs in data.items():
        rs = [r for r in runs if r["cell"] != "ref"]
        hops = [h for r in rs for h in r["hops"]]
        if not hops:
            continue
        lab = lambda L, H: f"{100 * sum(h['label'] == L for h in H) / max(1, len(H)):5.0f}%"
        same = [h for h in hops if not h.get("crossing")]; cross = [h for h in hops if h.get("crossing")]
        pres = [r for r in rs if r["last_hop"] == "preserved"]; lost = [r for r in rs if r["last_hop"] not in (None, "preserved")]
        vr = lambda R: f"{100 * sum(r['last'] for r in R) / max(1, len(R)):4.0f}% ({len(R)})"
        print(f"{d:16s} {len(hops):5d} {lab('preserved', hops):>9s} {lab('weakened', hops):>9s} {lab('absent', hops):>7s} "
              f"{lab('contradicted', hops):>7s} {lab('preserved', same):>14s} {lab('preserved', cross):>14s} "
              f"{vr(pres):>30s} {vr(lost):>12s}")


if __name__ == "__main__":
    main()
