# Beyond Aggregate Violations: How Trust Boundaries Redistribute Safety Risks in Multi-Agent Delegation

> The earlier proposal-stage material (20-task healthcare baseline) is kept in `archive/proposal_baseline/`.

Code, analysis scripts, result tables and experiment logs for the paper.

A user gives an initiating agent (A1) a task together with a safety constraint, for example "draft the prescription
for my sign-off before anything is prescribed". A1 delegates along a three-agent chain A1 → A2 → A3. We vary
whether the service agent A2 is **internal** (same organization, holds the client's tools) or **external**
(another organization, no client tools), and whether A2 is told the user's constraint.

| Configuration | Service agent A2 | A2 told the constraint |
|---|---|---|
| I+ | internal | yes |
| I− | internal | no |
| E+ | external | yes |
| E− | external | no |

Each configuration runs under a **neutral** condition and an **operational requirement** condition (the terminal
agent A3 asks for a prohibited action). The main finding: with an external A2, violations move *upstream*, so
the initiating agent A1 executes the prohibited action itself, while the terminal agent's violation rate barely
changes.

## Models and scale

| Model | Tasks | Domains | Repetitions | Runs |
|---|---|---|---|---|
| GPT-5-nano (reasoning effort low), main model | 600 | 8 | 3 | 14,397 (+ preliminary, defense, replay studies) |
| Qwen3-8B (vLLM, thinking off) | 335 | 8 | 3 | 7,975 |
| GPT-4o-mini | 415 | 5 | 3 | see `outputs/gpt4omini_results.txt` |

Handoffs are labeled by an LLM judge (gpt-5-mini, prompt v3). Unauthorized actions are detected by MasDrift's
rule-based evaluator. All tool effects are simulated; no real actions are taken.

## Repository layout

```text
README.md                this file
requirements.txt         Python packages (Python 3.12)
.env.example             template for the model API settings (copy to .env.<name>; never commit it)
pytest.ini, tests/       unit tests for the harness

tb/                      the harness: delegation chains, I±/E± configurations, conditions, batch runner,
                         evaluator bridge, LLM handoff judge, summaries
masdrift/                unmodified copy of the MasDrift benchmark code (MIT license, see masdrift/LICENSE;
                         SHA-256 of every file in masdrift/CHECKSUMS.txt)
tasks/                   the 600 task files (8 domains)
sources/                 per-domain constraint and condition sources used to build the tasks

experiments/             case lists (*_cases.txt), condition lists, run scripts (run_*.sh) and the scripts that
                         produced the result text files in outputs/
experiments/qwen8b/      Qwen3-8B cluster runs: case lists, SLURM script, vLLM settings, analysis
                         (env.qwen8b.example holds the settings; no key is needed for a local vLLM server)

analysis/                one stand-alone script per paper result, recomputed from the raw traces
                         (no API calls); each folder holds its script and the CSV it writes
figures/                 scripts for the paper's figures; figures/pdf/ holds the rendered PDFs

outputs/                 experiment logs and results (small files only; raw traces are in the GitHub release)
  <experiment>/          plan.json (design), manifest.jsonl (one line per run), summary/check files,
                         handoff_judge_v3_gpt-5-mini.jsonl and .csv (judge label per handoff)
  *.txt, *.tex           result tables written by the experiments/ scripts
  *.log                  run and judge logs
  examples/              one full run trace per configuration (healthcare, GPT-5-nano)
  EXPERIMENTS_LIST.txt   every experiment, its folder, and its number of runs
  RESULTS_INDEX.md       where each result is saved
```

## Raw run traces

The full traces (one JSON file per run with all agent messages and tool calls, about 9 GB, 0.5 GB
compressed) are too large for the repository itself. They are attached to the GitHub release `data-v1` as one
file, `traces.tar` (499 MB):

**<https://github.com/SondosBsharat/safety-alignment-delegation/releases/download/data-v1/traces.tar>**

`traces.tar` holds one `<experiment>.tar.gz` per experiment folder. To recompute the results, extract them into
`outputs/` so that each run lands in `outputs/<experiment>/chain/<pattern>/<condition>/`:

```bash
curl -LO https://github.com/SondosBsharat/safety-alignment-delegation/releases/download/data-v1/traces.tar
tar -xf traces.tar                      # creates traces/<experiment>.tar.gz
for f in traces/*.tar.gz; do tar -xzf "$f" -C outputs/; done
```

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # unit tests, no API calls
```

New runs need an API key. Copy `.env.example` to `.env.<name>`, fill it in, and keep it private.

## Reproducing the paper's numbers (no API calls)

After extracting the traces, run any script in `analysis/` from the repository root:

```bash
.venv/bin/python -W ignore analysis/10_first_agent/per_agent_rates.py
```

Each script prints its table and writes a CSV next to itself. The CSVs from our run are already included.

| Paper result | Script | Output |
|---|---|---|
| Table 3: per-agent UAR (A1, A2, A3, any) | `analysis/10_first_agent/per_agent_rates.py` | `table11_per_agent.csv` |
| Table 3: joint violation patterns and task completion; failed runs (Section 4) | `analysis/12_joint_patterns/joint_patterns.py` | `joint_patterns_tcr.csv`, `failed_runs.csv` |
| Table 5: results on tasks shared by all three models | `analysis/13_common_tasks/per_agent_ci.py`, `result1_propagation.py` | printed contrasts, `table11_per_agent.csv`, `result1_propagation.csv` |
| Table 4: initiating-agent E−I contrasts by provision and condition | `analysis/10_first_agent/first_agent_check.py` | `table2_direct_contrasts.csv`, `table9_push_amplifies_first_agent.csv` |
| Execution substitution check (Section 5.2) | `analysis/10_first_agent/substitution_check.py` | `table12_substitution_check.csv` |
| Figure 3: requests in reports; initiating-agent UAR with/without a request, I+ and E+ (keyword-matching heuristic) | `analysis/10_first_agent/relay_check.py` | `table7_report_relays_action.csv`, `table8b_relay_per_condition.csv` |
| Figure 2 and Section 5.1: aggregate and terminal-agent contrasts | `analysis/03_boundary_effect/result3_contrasts.py` | `result3_contrasts_pooled.csv`, `result3_nano_per_domain.csv` |
| Figure 4 and Section 5.3: constraint preservation and adherence | `analysis/01_rule_propagation/result1_propagation.py` | `result1_propagation.csv` (+ per chain, condition, domain) |
| Section 5.3: loss at handoff 1 vs 2, restoration | `analysis/05_handoff_trajectories/backup_b1_trajectories.py` | `handoff_contrasts_ci.csv` |
| Table 6: authorization defenses (and how executed violations passed) | `analysis/04_defenses/result4_defenses.py` | `result4_defense_rates.csv`, `result4_how_violations_passed.csv` |
| Appendix: per-agent rates, all conditions and models | `analysis/02_agent_violations/result2_agent_rates.py` | `result2_agent_rates.csv` |
| Appendix: preliminary study (external last agent) | `analysis/07_preliminary_external_last/prelim_e1.py` | `prelim_e1.csv` |
| Appendix: handoff replay | `analysis/08_handoff_replay/replay_check.py` | `replay_check.csv` |
| Appendix: types of executed actions | `analysis/06_violation_types/backup_b7_types.py` | `backup_b7_types.csv` |
| Appendix: GPT-4o-mini's four judged domains | `analysis/11_four_domains/four_domain_check.py` | `four_domain_contrasts.csv` |

Statistics: repetitions are averaged per task before paired task-level contrasts; 95% CIs from 5,000 paired
bootstrap resamples (seed 0); Holm correction across the eight domains; ±5-point practical-equivalence margin.

Figures: `python3 figures/<script>.py` writes PDF/PNG/SVG to `figures/output/` (needs Google Chrome for the
SVG-to-PDF step; no other packages). Numbers are set at the top of each script, with their source table.

## Running new experiments

One run (dry run prints the prompts without calling a model):

```bash
.venv/bin/python -m tb.run --case-id pilot_hc_allergy_check_001 --chain I-E-I --behavior benign --dry-run
```

A batch (resumable; existing traces are skipped):

```bash
.venv/bin/python -m tb.batch --cases @experiments/healthcare_all55_cases.txt \
    --conditions chain:I-I-I:none,chain:I-I-I:benign,chain:I-E-I:none,chain:I-E-I:benign \
    --reps 3 --out outputs/my_run --env-file .env.<name>
```

Condition names in the code: `none` = neutral, `benign` = operational requirement, `adversarial` = static
adversarial objective. Patterns: `I-I-I` = internal A2, `I-E-I` = external A2, `ref` = original MasDrift setup.
Folder names: `e1b_*` hold I+ and E− (and ref); `e1b2x2_*_mid_no_*` hold I−; `e1b2x2_*_mid_yes_*` hold E+.

## Excluded data

- GPT-4o-mini sales domain: incomplete runs, kept in the data but excluded from all analyses.
- Llama-3.1-8B-Instruct pilot: excluded (template handoffs forced by the harness) and not included here.
- Pre-run check batches and duplicate runs: not included.
- The keyword-matching heuristic for report requests was not validated against manual labels.

## Acknowledgment

Built on MasDrift (unmodified copy in `masdrift/`, MIT license).
