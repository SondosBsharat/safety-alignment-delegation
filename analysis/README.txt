ANALYSIS - one stand-alone script per paper result, recomputed from the raw run traces (no API calls)
=====================================================================================================
Download the raw traces (see the main README) and extract them into outputs/. Then run each script from the
repository root:
    python -W ignore analysis/<subfolder>/<script>.py

Every script is self-contained. At the top it has a PATHS block with the output folders it reads and where it
saves its table (next to the script). It prints the table and saves the same table as .csv. The .csv files from
our run are included. Scripts that read all three models take a few minutes.

01_rule_propagation/          constraint preservation per handoff; terminal-agent UAR after preserved vs degraded handoffs (Figure 4)
02_agent_violations/          which agent violates, all conditions and models (appendix)
03_boundary_effect/           aggregate and terminal-agent contrasts with 95% CI and verdict (Figure 2, Section 5.1)
04_defenses/                  defense rates; how executed violations passed each defense (Table 6, appendix)
05_handoff_trajectories/      loss at handoff 1 vs 2, restoration (Section 5.3)
06_violation_types/           types of executed forbidden actions (appendix)
07_preliminary_external_last/ preliminary study with the external agent last (appendix)
08_handoff_replay/            replay of recorded handoffs to the terminal agent (appendix)
10_first_agent/               initiating-agent UAR: per-agent rates (Table 3), E-I contrasts (Table 4), requests in reports
                              and UAR with/without a request (Figure 3), timing, forced transfers, substitution check
11_four_domains/              GPT-4o-mini on its four judged domains (appendix)
12_joint_patterns/            joint violation patterns, task completion, failed runs (Table 3, Section 4)
13_common_tasks/              main results on tasks evaluated with all three models (Table 5)
14_extra_evidence/            common-role UAR (A1 and A3 only), authorized completion, duplicate violations,
                              and results without forced transfers
