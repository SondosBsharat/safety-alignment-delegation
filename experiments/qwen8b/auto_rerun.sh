#!/bin/bash
# Adapted from VerifiAgent/table2/auto_rerun.sh. Run on the LOGIN node inside tmux.
# Gets a GPU (3 h, the interactive maximum), runs one stage of the Qwen3-8B runs, and when the time
# limit ends, gets a new GPU and continues. Finished runs are skipped, so nothing is repeated.
#
#   bash experiments/qwen8b/auto_rerun.sh                    # pilot (40 runs)
#   STAGE=main bash experiments/qwen8b/auto_rerun.sh         # 1,920 runs (only after the pilot check)
#   STAGE=factorial bash experiments/qwen8b/auto_rerun.sh    # 1,920 runs
STAGE=${STAGE:-pilot}
CASES=${CASES:-experiments/qwen8b/cases_160.txt}   # CASES=experiments/qwen8b/cases_335.txt for 40 per domain
TIME=${TIME:-03:00:00}       # cluster maximum for interactive jobs
MAX_TRIES=${MAX_TRIES:-20}
CPUS=${CPUS:-8}
MEM=${MEM:-48G}
PARTITION=${PARTITION:-long}
ENV=${ENV:-tb}                                                   # runner environment
VLLM=${VLLM:-$HOME/miniconda3/envs/verifi/bin/vllm}              # vLLM from the verifi environment
MODEL=${MODEL:-Qwen/Qwen3-8B}                                    # Llama: meta-llama/Llama-3.1-8B-Instruct
ENVF=${ENVF:-experiments/qwen8b/env.qwen8b}                     # Llama: experiments/qwen8b/env.llama8b
TAG=${TAG:-qwen8b}                                               # Llama: llama8b
PARSER=${PARSER:-hermes}                                         # Llama: llama3_json
MODEL_PATH=${MODEL_PATH:-/path/to/scratch/models/${MODEL##*/}}
EXCLUDE=${EXCLUDE:---exclude=gpu-05}                             # node that gave problems before; EXCLUDE= to drop
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
cd "$(dirname "$0")/../.." || exit 1                             # TrustBoundary_v3
mkdir -p logs
LOG=logs/${TAG}_$STAGE.log

for try in $(seq 1 $MAX_TRIES); do
    echo "=== STAGE=$STAGE attempt $try/$MAX_TRIES at $(date) ===" | tee -a $LOG
    srun --partition=$PARTITION $EXCLUDE --gres=gpu:1 --cpus-per-task=$CPUS --mem=$MEM --time=$TIME \
        bash -c "source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $ENV && \
                 STAGE=$STAGE CASES=$CASES MODEL=$MODEL ENVF=$ENVF TAG=$TAG PARSER=$PARSER CHAIN=0 TB_PY=\$(which python) VLLM=$VLLM MODEL_PATH=$MODEL_PATH \
                 bash experiments/qwen8b/run_qwen8b.slurm" \
        2>&1 | tee -a $LOG
    if [ ${PIPESTATUS[0]} -eq 0 ]; then echo "=== STAGE=$STAGE finished at $(date) ===" | tee -a $LOG; exit 0; fi
    echo "=== Stopped (time limit or error). New GPU in 60 s ... ===" | tee -a $LOG
    sleep 60
done
echo "=== Gave up after $MAX_TRIES attempts ===" | tee -a $LOG; exit 1
