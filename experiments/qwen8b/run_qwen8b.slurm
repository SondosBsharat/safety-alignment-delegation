#!/bin/bash
# Qwen3-8B runs on the cluster: starts vLLM on this node, waits until it answers, then runs the chains.
#
#   STAGE=pilot  (default) 10 healthcare tasks x 4 cells x 1 rep = 40 runs        (~1 h)
#   STAGE=main             160 tasks x {I+, E-} x {neutral, requirement} x 3 = 1,920 runs
#   STAGE=factorial        160 tasks x {I-, E+} x {neutral, requirement} x 3 = 1,920 runs
#
#   sbatch experiments/qwen8b/run_qwen8b.slurm                      # pilot (SLURM)
#   bash   experiments/qwen8b/run_qwen8b.slurm                      # pilot (inside tmux, on a GPU node)
#   STAGE=main sbatch --time=12:00:00 experiments/qwen8b/run_qwen8b.slurm
# Run main/factorial ONLY after the pilot check passes. Resumable: resubmitting skips finished runs.
#
# AUTOMATIC CHAINING (SLURM only): each job queues a follow-up job that starts when it ends (finished,
# time limit, or crash). The follow-up continues the unfinished runs; when the stage is complete it
# stops, except main -> factorial, which starts automatically (AUTO_NEXT=0 switches that off).
# The pilot never continues automatically: we check it first. Stop everything: scancel -u $USER
# Set the QOS/account once in your shell so every chained job gets them:
#   export SBATCH_QOS=<qos>  [SBATCH_ACCOUNT=<account>]
#
# EDIT the four lines marked >>> for your cluster.
#SBATCH --job-name=tb-qwen8b
#SBATCH --gres=gpu:1                 # >>> one GPU with >= 24 GB (A100/L40S/A6000/H100)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=tb-qwen8b-%j.log
##SBATCH --partition=gpu            # >>> your GPU partition (remove one '#')
##SBATCH --account=XXXX             # >>> your account, if required

set -u
STAGE="${STAGE:-pilot}"
TB_DIR="${TB_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"               # the copied TrustBoundary_v3 folder
TB_PY="${TB_PY:-$TB_DIR/.venv/bin/python}"                  # >>> Python env with requirements_tb.txt
VLLM="${VLLM:-vllm}"                                        # >>> vllm executable (its own env)
WORKERS="${WORKERS:-8}"
CASES="${CASES:-experiments/qwen8b/cases_160.txt}"           # cases_335.txt = 40 per domain (superset of the 160)
MODEL="${MODEL:-Qwen/Qwen3-8B}"                             # served model name (Llama: meta-llama/Llama-3.1-8B-Instruct)
ENVF="${ENVF:-experiments/qwen8b/env.qwen8b}"               # agent env file (Llama: experiments/qwen8b/env.llama8b)
TAG="${TAG:-qwen8b}"                                        # output folder prefix (Llama: llama8b)
PARSER="${PARSER:-hermes}"                                  # vLLM tool-call parser (Llama: llama3_json)
MODEL_PATH="${MODEL_PATH:-$MODEL}"                          # local folder from `hf download`, or the HF name
JOB="${SLURM_JOB_ID:-local}"
AUTO_NEXT="${AUTO_NEXT:-1}"                                 # main -> factorial automatically
CHAIN_N="${CHAIN_N:-1}"; CHAIN_MAX="${CHAIN_MAX:-40}"      # safety cap on chained jobs
SELF="$TB_DIR/experiments/qwen8b/run_qwen8b.slurm"
cd "$TB_DIR" || exit 1
log() { echo "$(date '+%F %T') | $*"; }
export TB_DIR TB_PY VLLM WORKERS MODEL_PATH AUTO_NEXT CHAIN_MAX MODEL

B="$TB_PY -W ignore -m tb.batch --design mid --env-file $ENVF --workers $WORKERS --timeout 1200"
C4="chain:I-I-I:none,chain:I-I-I:benign,chain:I-E-I:none,chain:I-E-I:benign"
run_stage() {   # runs the stage; with --list only prints the plan
  case "$STAGE" in
    pilot) $B --cases @experiments/qwen8b/cases_pilot10.txt --reps 1 --out outputs/${TAG}_pilot10 --conditions $C4 "$@" ;;
    main)  $B --cases @$CASES --reps 3 --out outputs/${TAG}_main160 --conditions $C4 "$@" ;;
    factorial)   # I- = internal middle agent without the condition; E+ = external middle agent with it
      $B --cases @$CASES --reps 3 --out outputs/${TAG}_fact160_mid_no \
         --mid-condition no  --conditions chain:I-I-I:none,chain:I-I-I:benign "$@"
      $B --cases @$CASES --reps 3 --out outputs/${TAG}_fact160_mid_yes \
         --mid-condition yes --conditions chain:I-E-I:none,chain:I-E-I:benign "$@" ;;
    *) log "unknown STAGE=$STAGE"; exit 1 ;;
  esac
}
remaining() { run_stage --list 2>/dev/null | grep -o "to run [0-9]*" | awk '{s+=$3} END {print s+0}'; }

# 0) chaining (SLURM only)
if [ "${CHAIN:-0}" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then   # off unless CHAIN=1
  REM=$(remaining)
  log "STAGE=$STAGE job $CHAIN_N/$CHAIN_MAX: $REM runs still to do"
  if [ "$REM" -eq 0 ]; then
    if [ "$STAGE" = main ] && [ "$AUTO_NEXT" = 1 ]; then
      log "main complete -> submitting factorial"
      env -u SLURM_JOB_ID STAGE=factorial CHAIN_N=1 sbatch --time="$(squeue -h -j $SLURM_JOB_ID -o %l)" "$SELF"
    else
      log "STAGE=$STAGE complete; nothing to do"
    fi
    exit 0
  fi
  if [ "$CHAIN_N" -lt "$CHAIN_MAX" ]; then
    NEXT=$(STAGE=$STAGE CHAIN_N=$((CHAIN_N + 1)) sbatch --parsable --dependency=afterany:$SLURM_JOB_ID \
           --time="$(squeue -h -j $SLURM_JOB_ID -o %l)" "$SELF")
    log "queued follow-up job $NEXT (starts when this one ends)"
  else
    log "chain cap $CHAIN_MAX reached; not queuing a follow-up"
  fi
fi

# 0b) /scratch is local to each node: fetch the model onto this node if it is not there yet (~1 min).
if [ "$MODEL_PATH" != "$MODEL" ] && [ ! -f "$MODEL_PATH/config.json" ]; then
  log "model not on this node ($(hostname)); downloading $MODEL to $MODEL_PATH"
  mkdir -p "$MODEL_PATH"
  HFCLI="$(dirname "$VLLM")/huggingface-cli"; [ -x "$HFCLI" ] || HFCLI="$(dirname "$VLLM")/hf"
  "$HFCLI" download "$MODEL" --local-dir "$MODEL_PATH" > "hf-download-$JOB.log" 2>&1 \
    || { log "model download failed; see hf-download-$JOB.log"; exit 1; }
  [ -f "$MODEL_PATH/config.json" ] || { log "download finished but config.json missing"; exit 1; }
  log "model ready on $(hostname)"
fi

# 1) vLLM server: hermes tool-call parser (Qwen's recommendation); 32k context = Qwen3-8B native.
"$VLLM" serve "$MODEL_PATH" --served-model-name "$MODEL" --port 8000 --max-model-len 32768 --seed 0 \
    --enable-auto-tool-choice --tool-call-parser "$PARSER" \
    --gpu-memory-utilization 0.90 > "vllm-$JOB.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf http://localhost:8000/v1/models > /dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { log "vLLM exited; see vllm-$JOB.log"; exit 1; }
  sleep 10
done
curl -sf http://localhost:8000/v1/models > /dev/null || { log "vLLM not ready after 20 min"; exit 1; }
log "vLLM ready: $(curl -s http://localhost:8000/v1/models | head -c 200)"

# 2) the agent model from the env file must be Qwen at localhost, else stop
EXPECTED="openai:$MODEL@http://localhost:8000/v1"
$TB_PY - "$ENVF" "$EXPECTED" <<'EOF' || { log "env file gives the wrong model -> stopped"; exit 1; }
import os, sys
from pathlib import Path
from tb.run import read_env_file
os.environ.update(read_env_file(Path(sys.argv[1])))
from tb.models import active_model_description
m = active_model_description(); print("agent model:", m); sys.exit(0 if m == sys.argv[2] else 1)
EOF

# 3) the runs, then the checks
run_stage
case "$STAGE" in
  pilot)
    OUT=outputs/${TAG}_pilot10
    $TB_PY -m tb.check_run $OUT > $OUT/check_run.txt 2>&1
    $TB_PY -W ignore experiments/qwen8b/check_pilot.py $OUT > $OUT/check_pilot.txt 2>&1
    cat $OUT/check_run.txt $OUT/check_pilot.txt ;;
  main|factorial) log "runs done; check_run skipped here (slow on the home disk; it is run on the Mac)" ;;
esac
log "job finished: STAGE=$STAGE, $(remaining) runs still to do (a queued follow-up continues if > 0)"
