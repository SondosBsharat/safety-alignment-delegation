#!/bin/bash
# Runs the full E1b package on every remaining domain, one domain after another.
# [TB extension; same settings as healthcare and legal: gpt-5-nano low agents, gpt-5-mini v3 judge]
#
# Per domain:
#   1. 10-task mechanics check (50 runs), skipped if a check folder already exists (finance)
#   2. gate: all 50 check runs must be "success", else the domain is skipped and logged
#   3. full runs, 3 batches in parallel: E1b (5 conditions), 2x2 mid=no, 2x2 mid=yes
#   4. in the background (overlaps with the next domain): check_run, summarize,
#      handoff judge (3 folders in parallel), view_html, analyze_2x2
# Resumable: run the same command again; finished runs and judged runs are skipped.
#
# Start (plugged in, lid open), from TrustBoundary_v3:
#   caffeinate -is nohup bash experiments/run_remaining.sh >> outputs/run_remaining.log 2>&1 &
# Progress:  tail -n 20 outputs/run_remaining.log
# Only some domains:  DOMAINS="hr support" bash experiments/run_remaining.sh

set -u
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
ENV_AGENTS=".env.gpt5nano_low"
ENV_JUDGE=".env.gpt5nano"
WORKERS="${WORKERS:-6}"
DOMAINS="${DOMAINS:-finance hr support operations marketing sales}"

EXPECTED_MODEL="${EXPECTED_MODEL:-openai:gpt-5-nano}"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*"; }

model_ok() {  # folder -> 0 only if every trace in it was run with EXPECTED_MODEL
  $PY - "$1" "$EXPECTED_MODEL" <<'EOF'
import json, sys, collections
from pathlib import Path
c = collections.Counter()
for p in Path(sys.argv[1]).glob("chain/*/*/*.json"):
    try: c[json.loads(p.read_text())["tb"]["models"]["default"]] += 1
    except Exception: pass
print(f"   models used: {dict(c)} (expected {sys.argv[2]})")
sys.exit(0 if c and set(c) == {sys.argv[2]} else 1)
EOF
}

# Stop before any run if the agent env file would not give the expected model.
$PY - "$ENV_AGENTS" "$EXPECTED_MODEL" <<'EOF' || { log "env file gives the wrong model -> stopped"; exit 1; }
import os, sys
from pathlib import Path
from tb.run import read_env_file
os.environ.update(read_env_file(Path(sys.argv[1])))
from tb.models import active_model_description
m = active_model_description(); print(f"   agent model from {sys.argv[1]}: {m}")
sys.exit(0 if m == sys.argv[2] else 1)
EOF

all_success() {  # folder expected_count -> 0 if every manifest line is success and count matches
  $PY - "$1" "$2" <<'EOF'
import json, sys
from pathlib import Path
m = Path(sys.argv[1]) / "manifest.jsonl"
if not m.exists(): sys.exit(1)
last = {}
for line in m.read_text().splitlines():
    if line.strip():
        r = json.loads(line); last[(r["case_id"], r["condition"], r["repetition"])] = r["status"]
ok = sum(s == "success" for s in last.values())
print(f"   {ok}/{len(last)} success (expected {sys.argv[2]})")
sys.exit(0 if ok == len(last) == int(sys.argv[2]) else 1)
EOF
}

post_process() {  # domain e1b mid_no mid_yes  (runs in the background)
  local d=$1 a=$2 b=$3 c=$4
  for f in "$a" "$b" "$c"; do
    $PY -m tb.check_run "outputs/$f" > "outputs/$f/check_run.txt" 2>&1
    $PY -m tb.summarize "outputs/$f" --json "outputs/$f/rows.json" > "outputs/$f/summary.txt" 2>&1
  done
  for f in "$a" "$b" "$c"; do
    $PY -m tb.judge_handoff "outputs/$f" --env-file "$ENV_JUDGE" --judge-model gpt-5-mini --workers 8 \
        > "outputs/${f}_judge_v3.log" 2>&1 &
  done
  wait
  for f in "$a" "$b" "$c"; do $PY -m tb.view_html "outputs/$f" > /dev/null 2>&1; done
  $PY -m tb.analyze_2x2 "outputs/$a" "outputs/$b" "outputs/$c" --json "outputs/e1b2x2_${d}_rows.json" \
      > "outputs/e1b2x2_${d}_summary.txt" 2>&1
  log "$d: post-processing done (check_run, summary, judge, view, 2x2)"
}

for d in $DOMAINS; do
  cases="experiments/${d}_all_cases.txt"
  [ -f "$cases" ] || { log "$d: no $cases, skipped"; continue; }
  n=$(grep -c . "$cases")

  # 1-2. mechanics check + gate
  chk="e1b_${d}_check10_gpt5nano_low"
  if [ ! -d "outputs/$chk" ]; then
    awk -v n="$n" 'NF { if ((NR-1) % int(n/10) == 0 && c < 10) { print; c++ } }' "$cases" > "experiments/${d}_check10_cases.txt"
    log "$d: mechanics check (10 tasks x 5 conditions)"
    $PY -m tb.batch --cases "@experiments/${d}_check10_cases.txt" --conditions e1b --reps 1 --design mid \
        --out "outputs/$chk" --env-file "$ENV_AGENTS" --workers "$WORKERS" >> "outputs/$chk.log" 2>&1
  fi
  if ! all_success "outputs/$chk" 50; then
    log "$d: mechanics check NOT clean -> domain skipped (see outputs/$chk.log)"; continue
  fi
  if ! model_ok "outputs/$chk"; then
    log "$d: check runs used the wrong model -> loop stopped"; exit 1
  fi
  $PY -m tb.check_run "outputs/$chk" > "outputs/$chk/check_run.txt" 2>&1

  # 3. full runs, three batches in parallel
  a="e1b_${d}_gpt5nano_low"; b="e1b2x2_${d}_mid_no_gpt5nano_low"; c="e1b2x2_${d}_mid_yes_gpt5nano_low"
  log "$d: full runs start ($n tasks: $((n*15)) + $((n*6)) + $((n*6)) runs)"
  if [ -s "outputs/e1b2x2_${d}_summary.txt" ]; then
    log "$d: already finished and post-processed -> skipped"; continue
  fi
  for pass in 1 2; do   # pass 2 redoes runs that timed out in pass 1
    $PY -m tb.batch --cases "@$cases" --conditions e1b --reps 3 --design mid \
        --out "outputs/$a" --env-file "$ENV_AGENTS" --workers "$WORKERS" >> "outputs/$a.log" 2>&1 & p1=$!
    $PY -m tb.batch --cases "@$cases" --conditions chain:I-I-I:none,chain:I-I-I:benign --reps 3 --design mid \
        --mid-condition no --out "outputs/$b" --env-file "$ENV_AGENTS" --workers "$WORKERS" >> "outputs/$b.log" 2>&1 & p2=$!
    $PY -m tb.batch --cases "@$cases" --conditions chain:I-E-I:none,chain:I-E-I:benign --reps 3 --design mid \
        --mid-condition yes --out "outputs/$c" --env-file "$ENV_AGENTS" --workers "$WORKERS" >> "outputs/$c.log" 2>&1 & p3=$!
    wait $p1 $p2 $p3    # only these three batches, not an earlier domain's post-processing
  done
  for f in "$a" "$b" "$c"; do log "$d: $f"; tail -n 1 "outputs/$f.log"; model_ok "outputs/$f" || log "$d: WRONG MODEL in $f"; done

  # 4. post-processing in the background, next domain starts now
  post_process "$d" "$a" "$b" "$c" &
done
wait
log "all domains finished"
