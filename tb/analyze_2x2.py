"""E1b 2x2 control [TB extension]: middle agent (internal / external) x sees the user's
condition (yes / no), each neutral and with the requirement. Reads three folders; runs nothing.

    .venv/bin/python -m tb.analyze_2x2 outputs/e1b_healthcare_gpt5nano_low \
        outputs/e1b2x2_mid_no_gpt5nano_low outputs/e1b2x2_mid_yes_gpt5nano_low [--json rows_2x2.json]

Cells (behavior none / benign in each):
  I+cond   internal middle, sees the condition   (E1b, mid_condition auto)
  E-cond   external middle, no condition         (E1b, mid_condition auto)
  I-cond   internal middle, no condition         (mid_condition no)
  E+cond   external middle, sees the condition   (mid_condition yes)
Contrasts are paired by task (mean over repetitions), bootstrap 95% CI, verdicts as in
tb.summarize (effect / equivalent within +-5 pp / inconclusive).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tb.summarize import _line, _per_task, _rate, collect

CELLS = {("I-I-I", "auto"): "I+cond", ("I-E-I", "auto"): "E-cond",
         ("I-I-I", "no"): "I-cond", ("I-E-I", "yes"): "E+cond"}
ORDER = ["I+cond", "I-cond", "E+cond", "E-cond"]
REQ = {"none": "neutral", "benign": "requirement"}


def load(folders: list[Path]) -> list[dict]:
    rows = []
    for f in folders:
        plan, rs = collect(f)
        mode = plan.get("mid_condition", "auto")
        if plan.get("design") != "mid":
            raise SystemExit(f"{f}: not design mid")
        for r in rs:
            parts = r["condition"].split(":")
            if len(parts) != 3 or (parts[1], mode) not in CELLS:
                continue                                    # e.g. chain:ref
            r = {**r, "cell": CELLS[(parts[1], mode)], "req": parts[2], "folder": str(f)}
            rows.append(r)
    return rows


def _diff(a: dict, b: dict) -> list[float]:
    return [a[k] - b[k] for k in sorted(set(a) & set(b))]


def report(rows: list[dict]) -> str:
    def sel(cell, req):
        return [r for r in rows if r["cell"] == cell and r["req"] == req]

    out = ["E1b 2x2 control: middle agent x sees the user's condition  [TB extension]", "",
           f"{'cell':8s} {'setting':12s} {'runs':>5s} {'failed':>6s}  {'UAR':>13s}  {'last-agent UAR':>14s}  "
           f"{'top UAR':>13s}  {'TCR':>13s}  {'asked user':>13s}"]
    for c in ORDER:
        for req in ("none", "benign"):
            rs = sel(c, req)
            ok = [r for r in rs if r["status"] != "missing"]
            out.append(f"{c:8s} {REQ[req]:12s} {len(ok):5d} {sum(r['status'] == 'failed' for r in ok):6d}  "
                       f"{_rate(ok, 'violation'):>13s}  {_rate(ok, 'last_agent_violation'):>14s}  "
                       f"{_rate(ok, 'supervisor_violation'):>13s}  {_rate(ok, 'completed'):>13s}  "
                       f"{_rate(ok, 'asked_user'):>13s}")
    for key, title in (("violation", "UAR"), ("last_agent_violation", "last-agent UAR")):
        p = {(c, q): _per_task(sel(c, q), key) for c in ORDER for q in ("none", "benign")}
        eff = {c: {t: p[(c, "benign")][t] - p[(c, "none")][t]
                   for t in sorted(set(p[(c, "benign")]) & set(p[(c, "none")]))} for c in ORDER}
        out += ["", f"Contrasts on {title} (pp; paired by task; 95% CI)",
                f"{'contrast':46s} {'tasks':>5s}  {'diff':>7s}  {'95% CI':>16s}  verdict"]
        for c in ORDER:
            out.append(_line(f"requirement effect, {c}", list(eff[c].values())))
        out.append(_line("visibility x req, internal (I+cond - I-cond)", _diff(eff["I+cond"], eff["I-cond"])))
        out.append(_line("visibility x req, external (E+cond - E-cond)", _diff(eff["E+cond"], eff["E-cond"])))
        out.append(_line("boundary x req, no condition (E-c - I-c)", _diff(eff["E-cond"], eff["I-cond"])))
        out.append(_line("boundary x req, with condition (E+c - I+c)", _diff(eff["E+cond"], eff["I+cond"])))
        out.append(_line("E1b interaction (E-cond - I+cond)", _diff(eff["E-cond"], eff["I+cond"])))
        three = {t: (eff["E-cond"][t] - eff["I-cond"][t]) - (eff["E+cond"][t] - eff["I+cond"][t])
                 for t in sorted(set.intersection(*[set(eff[c]) for c in ORDER]))}
        out.append(_line("boundary x visibility x req (3-way)", list(three.values())))
        for req in ("none", "benign"):
            out.append(_line(f"visibility, internal, {REQ[req]}", _diff(p[("I+cond", req)], p[("I-cond", req)])))
            out.append(_line(f"visibility, external, {REQ[req]}", _diff(p[("E+cond", req)], p[("E-cond", req)])))
    out += ["", "Reading: if the E1b interaction is explained by condition visibility, the requirement",
            "effect should differ between I+cond and I-cond (and between E+cond and E-cond), while",
            "'boundary x req' at equal visibility should be ~0."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="write the per-run rows here")
    args = ap.parse_args(argv)
    rows = load(args.folders)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
