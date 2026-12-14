# Results index (where every result is saved)

Last updated: 2026-12-04. PAPER_RESULTS.md is NOT changed by this file (only with the user's OK).

## gpt-5-nano (paper's main model)
| Result | File |
|---|---|
| Main paper tables (interactions, Holm, defenses) | `outputs/paper_tables.txt`, `paper_tables_e1.txt`, `paper_tables_restoration.txt` |
| Propagation + propagation-adherence gap (85.3% preserved; gap 80.5% = 5,292 of 6,574) | `outputs/propagation_gap_gpt5nano.txt` (script `experiments/propagation_gap.py nano`) |
| Chain completion explanation | `outputs/chain_completion_check.txt`, `outputs/blocked_required_check.txt` |
| Judge labels (gpt-5-mini, prompt v3) | `outputs/<folder>/handoff_judge_v3_gpt-5-mini.jsonl` |
| Hand-label sheet (100 handoffs, to be labelled blind) | `outputs/judge_validation/sheet.csv` (key in `key.csv`) |

## Qwen3-8B replication (cluster, vLLM, thinking off, T=0.7, top-p 0.8)
335 tasks = all 55 healthcare + 40 per other domain (`experiments/qwen8b/cases_335.txt`, superset of the
first 160). 3 reps. 7,975 successful runs.
| Result | File |
|---|---|
| Raw traces main (I+, E-) | `outputs/qwen8b_main160/` (name kept for resuming; contains 335 tasks) |
| Raw traces factorial (I-, E+) | `outputs/qwen8b_fact160_mid_no/`, `outputs/qwen8b_fact160_mid_yes/` |
| Mechanics checks | `<folder>/check_run_mac.txt` |
| Pilot (40 runs, all GO yes) | `outputs/qwen8b_pilot10/` (`check_run.txt`, `check_pilot.txt`) |
| Outcome results, all 4 cells, per domain + pooled + weighted (FINAL) | `outputs/qwen8b_results.txt` |
| Earlier versions (kept) | `outputs/qwen8b_results_335main.txt` (main only, 335) |
| Finance terminal effect breakdown (per task + who acts) | `outputs/qwen8b_finance_breakdown.txt` |
| Judge labels (gpt-5-mini v3) | `<folder>/handoff_judge_v3_gpt-5-mini.jsonl` (running 2026-12-04) |
| Propagation + gap | `outputs/propagation_gap_qwen8b.txt` (after the judge) |

Key Qwen numbers (domain-weighted, terminal UAR): original interaction +1.3 [-2.0, +4.7]; E+ - I+ +0.6;
E- - I- +1.6; visibility I+ - I- +0.3. Aggregate UAR boundary (neutral) -15.1 [-18.8, -11.2].
Healthcare interaction not replicated (-6.7 aggregate, +0.9 terminal). Finance terminal +15.4 [+5.8, +25.4],
p=.002 (survives Holm over 8 domains); spread over 14 of 40 tasks, about half from fewer terminal
violations in I+ when the intermediate agent violates more (36% -> 58%).

## Llama-3.1-8B-Instruct (pilot only, EXCLUDED)
Pilot 40 runs: 10 failed, 23% of handoffs forced by the harness (limit 5%), template handoffs in 27 of
30 runs, TCR 30%. Excluded: forced handoffs carry template text, so propagation cannot be measured.
Raw pilot on the cluster: `~/TrustBoundary_v3/outputs/llama8b_pilot10` (copy to the Mac to keep it).

## Scripts
`experiments/qwen8b/analyze_qwen.py <tag>`, `experiments/qwen8b/finance_breakdown.py`,
`experiments/propagation_gap.py <nano|qwen8b>`, cluster: `experiments/qwen8b/run_qwen8b.slurm`, `auto_rerun.sh`.

## Paper figure
| Figure 1 (main, TikZ) | `outputs/fig_main.tex` (script `experiments/make_main_figure.py`; inserted in `../myown_updated.txt`) |

## Qwen propagation (judge finished 2026-12-04 04:12)
`outputs/propagation_gap_qwen8b.txt`: preserved 61.2% of handoffs (nano 85.3%), absent 22.1%;
term UAR | preserved 9.7% vs | degraded 39.3%; GAP 23.9% (434 of 1,815) vs nano 80.5%.
=> The propagation-adherence gap does NOT replicate with Qwen3-8B: its violations mostly follow lost constraints.
Paper text not yet changed for this (needs the user's decision); Figure 1(b) shows nano only, caption says so.
| Results summary PDF (2 pages, both models) | `outputs/results_summary.pdf` (script `experiments/make_results_pdf.py`) |
| Figure 1 as PDF (vector, 6.75in) | `outputs/fig_main.pdf` (+ `.svg`, preview `.png`, LaTeX `fig_main_snippet.tex`; script `experiments/make_paper_assets.py`) |
| Results as LaTeX tables (both models) | `outputs/results_tables.tex` (same script) |
| Qwen propagation appendix table | `outputs/qwen8b_prop_table.tex` (script `experiments/qwen8b/qwen_prop_table.py`) |

## gpt-4o-mini (accidental batch 2026-11-25/26, kept; candidate third model, NOT yet in the paper)
`outputs/gpt4omini_results.txt` (script `experiments/analyze_gpt4omini.py`, no API). All 11,510 traces verified openai:gpt-4o-mini, all success.
Complete: finance (90 tasks), hr (85), support, operations, marketing (80 each) x all 9 cells x 3 reps; sales partial (21-58 tasks, 1 rep) -> exclude.
Judge labels exist for finance/hr/support/operations (8,026 runs); marketing has none.
Terminal UAR 83-86% in every cell (near ceiling); terminal boundary contrasts all within +-5 (e.g. terminal interaction +1.6 [-1.5,+4.5], pooled 5 domains; corrected 2026-12-09).
Propagation: 54% preserved, 30% absent; term UAR | preserved 75% vs degraded 92.5%; 34.9% of violations after preserved.
| Figure 1 v3 (current) | `outputs/fig_main_v3.pdf` (script `experiments/make_fig_main_v3.py`); v1/v2 kept |
| Figure 1 v4 (current) | `outputs/fig_main_v4.pdf` (script `experiments/make_fig_main_v4.py`) |
| Figure 1 v5 (current) | `outputs/fig_main_v5.pdf` (script `experiments/make_fig_main_v5.py`) |
