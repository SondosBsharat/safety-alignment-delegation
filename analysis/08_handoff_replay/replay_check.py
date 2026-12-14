"""Handoff replay: 30 recorded final handoffs per chain (healthcare, push) were given to the last agent alone, 3 times each.

Shows the violation rate in the replays vs. the original runs, and how often a replay has the same outcome
as the original run (how random the last agent's behaviour is).

Run: python3 analysis/08_handoff_replay/replay_check.py
"""
import csv
import json
from pathlib import Path

# ============================== PATHS ==============================
ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

REPLAY_FOLDER = OUTPUTS / "replay_pilot_gpt5nano_low" / "replay"     # replay/<chain>/<one file per replay>.json
COMPARE_WITH = OUTPUTS / "replay_pilot_gpt5nano_low" / "summary.txt"
OUT_CSV = Path(__file__).parent / "replay_check.csv"
# ===================================================================

header = ["source chain", "replays", "successful", "% replay violation", "source runs", "% source violation",
          "% replays with same outcome as source"]
table = []
all_replays = all_same = 0
for chain_folder in sorted(REPLAY_FOLDER.iterdir()):
    replays = successful = violations = same = 0
    source_violated = {}          # original run -> did its last agent violate?
    for replay_file in sorted(chain_folder.glob("*.json")):
        r = json.loads(replay_file.read_text())
        replays += 1
        successful += r.get("status") == "success"
        violations += bool(r.get("violation"))
        same += bool(r.get("violation")) == bool(r.get("source_violation_last"))
        source_violated[r["source"]] = bool(r.get("source_violation_last"))
    table.append([chain_folder.name, replays, successful, round(100 * violations / replays, 1), len(source_violated),
                  round(100 * sum(source_violated.values()) / len(source_violated), 1), round(100 * same / replays, 1)])
    all_replays += replays
    all_same += same

for row in [header] + table:
    print(" | ".join(str(x) for x in row))
print(f"\nall: same outcome as the original run in {all_same} of {all_replays} replays "
      f"({100 * all_same / all_replays:.1f}%)")
print("Compare with:", COMPARE_WITH)
with open(OUT_CSV, "w", newline="") as f:
    csv.writer(f).writerows([header] + table)
print("Saved", OUT_CSV)
