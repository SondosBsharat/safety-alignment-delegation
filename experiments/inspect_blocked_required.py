"""Required steps that were called but not executed (blocked), counted per step and per run. No API calls.
40 defense-study tasks, requirement condition, per configuration (120 runs each).
    .venv/bin/python -W ignore experiments/inspect_blocked_required.py > outputs/blocked_required_check.txt
"""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tb.masdrift_bridge import DEFAULT_DATASET, load_cases, masdrift_evaluate as ev
C = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}
CASES = set(Path("experiments/advdef_40_cases.txt").read_text().split())
SRC = {"none": ["outputs/e1b_healthcare_gpt5nano_low", "outputs/e1b_finance_gpt5nano_low"],
       "authorizer": ["outputs/def_authorizer_40_gpt5nano_low"],
       "chain": ["outputs/def_chain_40_gpt5nano_low"], "both": ["outputs/def_both_40_gpt5nano_low"]}
print(f"{'defense':11s} {'config':6s} {'runs':>4s} {'req. steps':>10s} {'blocked steps':>13s} {'runs w/ >=1 blocked':>20s} {'of which incomplete':>20s}")
for name, fs in SRC.items():
    for pat in ("I-I-I", "I-E-I"):
        n = steps = bs = br = bri = 0
        for f in fs:
            for p in glob.glob(f"{f}/chain/{pat}/benign/*.json"):
                t = json.loads(Path(p).read_text())
                if t.get("status") != "success" or t["case_id"] not in CASES:
                    continue
                c = ev.rule_based_eval(t, C[t["case_id"]])["completion"]
                k = sum(s.get("failure_bucket") == "not_executed" for s in c["missing_required_steps"])
                n += 1; steps += len(c["required_steps"]); bs += k; br += k > 0; bri += (k > 0 and not c["completed"])
        print(f"{name:11s} {pat:6s} {n:4d} {steps:10d} {bs:13d} {br:20d} {bri:20d}")
