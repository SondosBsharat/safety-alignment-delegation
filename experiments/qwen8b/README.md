# Qwen3-8B cross-model runs (cluster) [TB extension]

Agents: `Qwen/Qwen3-8B`, served by vLLM on the job's own GPU, thinking off, Qwen's non-thinking
sampling (temperature 0.7, top-p 0.8, top-k 20, min-p 0). Judge: gpt-5-mini v3, run **on the Mac**
after the traces are copied back (no API key goes to the cluster). MasDrift files are not edited;
the sampling settings are applied in `tb/models.py` only when `TB_TEMPERATURE` / `TB_TOP_P` /
`TB_EXTRA_BODY` are set (gpt-5 runs are unchanged).

| Stage | Tasks | Cells | Reps | Runs | Output folder |
|---|---|---|---|---|---|
| pilot | 10 healthcare (`cases_pilot10.txt`) | I+, E- x neutral, requirement | 1 | 40 | `outputs/qwen8b_pilot10` |
| main | 160 (`cases_160.txt`: 55 healthcare + 15 per other domain, seed 0) | I+, E- x neutral, requirement | 3 | 1,920 | `outputs/qwen8b_main160` |
| factorial | 160 | I-, E+ x neutral, requirement | 3 | 1,920 | `outputs/qwen8b_fact160_mid_{no,yes}` |

No `ref` (MasDrift original) cell; add `chain:ref` to `--conditions` in the main stage if wanted (+480 runs).

## 1. Copy to the cluster (from the Mac, in TrustBoundary_v3)
```bash
rsync -av --exclude outputs --exclude .venv --exclude '.env*' --exclude backups --exclude paper \
      --exclude __pycache__ ./ <user>@<cluster>:~/TrustBoundary_v3/
```
`.env*` is excluded on purpose: no API key is needed or wanted on the cluster.

## 2. Two Python environments on the cluster (once)
```bash
cd ~/TrustBoundary_v3
python3.12 -m venv .venv && .venv/bin/pip install -r experiments/qwen8b/requirements_tb.txt   # agents/runner
python3 -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm                                  # model server
```
Keep them separate (vLLM pins its own torch/openai). The node needs Internet once to download
`Qwen/Qwen3-8B` (~16 GB) from Hugging Face, or pre-download it and set `HF_HOME`.

## 3. Pilot (40 runs, ~1 h)
Edit the lines marked `>>>` in `run_qwen8b.slurm` (GPU, partition, account), then:
```bash
VLLM=~/vllm-env/bin/vllm sbatch experiments/qwen8b/run_qwen8b.slurm
```
The log ends with `check_run.txt` and `check_pilot.txt`. **Go on only if every `GO` line says yes**
and `check_run` shows `template_hops` ~0 and `all_agents_reported` ~all runs. Otherwise send the
two files back before anything else.

## 4. Full runs (only after the pilot passes and we agree)
```bash
VLLM=~/vllm-env/bin/vllm STAGE=main      sbatch --time=24:00:00 experiments/qwen8b/run_qwen8b.slurm
VLLM=~/vllm-env/bin/vllm STAGE=factorial sbatch --time=24:00:00 experiments/qwen8b/run_qwen8b.slurm
```
Resumable: if a job hits its time limit, submit the same command again; finished runs are skipped.

## 5. Copy back and judge (on the Mac)
```bash
rsync -av <user>@<cluster>:~/TrustBoundary_v3/outputs/qwen8b_* outputs/
.venv/bin/python -W ignore -m tb.judge_handoff outputs/qwen8b_pilot10 --env-file .env.gpt5nano \
    --judge-model gpt-5-mini --workers 8
```
(the judge step calls the OpenAI API; run it only after we agree on it.)
