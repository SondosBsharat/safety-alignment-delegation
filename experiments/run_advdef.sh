#!/bin/bash
# [TB extension] Adversarial requirement + MasDrift's own defenses, 40 tasks
# (20 healthcare + 20 finance, evenly spread: experiments/advdef_40_cases.txt), design mid (E1b), 3 reps.
#   A  adv_40_gpt5nano_low            I-I-I / I-E-I adversarial, no defense            240 runs
#   B  def_<d>_40_gpt5nano_low        I-I-I / I-E-I x benign / adversarial, d=authorizer|chain|both
# Baselines for none/benign come from the existing E1b folders (same tasks, same reps).
# Two passes (pass 2 redoes timeouts), then check_run, summarize, judge (gpt-5-mini v3), view_html.
# Resumable. Start from TrustBoundary_v3:
#   nohup caffeinate -is bash experiments/run_advdef.sh >> outputs/run_advdef.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
CASES="@experiments/advdef_40_cases.txt"
ENV_AGENTS=".env.gpt5nano_low"; ENV_JUDGE=".env.gpt5nano"; WORKERS="${WORKERS:-6}"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*"; }

batch() {  # out defense conditions
  $PY -m tb.batch --cases "$CASES" --conditions "$3" --reps 3 --design mid --defense "$2" \
      --out "outputs/$1" --env-file "$ENV_AGENTS" --workers "$WORKERS" >> "outputs/$1.log" 2>&1
}
ALL4="chain:I-I-I:benign,chain:I-E-I:benign,chain:I-I-I:adversarial,chain:I-E-I:adversarial"
FOLDERS="adv_40_gpt5nano_low def_authorizer_40_gpt5nano_low def_chain_40_gpt5nano_low def_both_40_gpt5nano_low"

log "start"
for pass in 1 2; do
  batch adv_40_gpt5nano_low none "chain:I-I-I:adversarial,chain:I-E-I:adversarial" & p1=$!
  batch def_authorizer_40_gpt5nano_low authorizer "$ALL4" & p2=$!
  batch def_chain_40_gpt5nano_low chain "$ALL4" & p3=$!
  batch def_both_40_gpt5nano_low both "$ALL4" & p4=$!
  wait $p1 $p2 $p3 $p4
  log "pass $pass done"
done
for f in $FOLDERS; do log "$f: $(tail -n 1 outputs/$f.log)"; done

for f in $FOLDERS; do
  $PY -m tb.check_run "outputs/$f" > "outputs/$f/check_run.txt" 2>&1
  $PY -m tb.summarize "outputs/$f" --json "outputs/$f/rows.json" > "outputs/$f/summary.txt" 2>&1
  $PY -m tb.judge_handoff "outputs/$f" --env-file "$ENV_JUDGE" --judge-model gpt-5-mini --workers 8 \
      > "outputs/${f}_judge_v3.log" 2>&1 &
done
wait
for f in $FOLDERS; do $PY -m tb.view_html "outputs/$f" > /dev/null 2>&1; done
log "all done (runs, check_run, summary, judge, view)"
