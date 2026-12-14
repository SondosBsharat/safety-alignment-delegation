"""Write paper/appendix_results.tex: every results table, generated from the saved summaries.

Reads (no API calls, no traces): outputs/paper_tables.txt, outputs/paper_tables_e1.txt,
outputs/paper_tables_restoration.txt, outputs/advdef_40_summary.txt.
Hand-entered tables (pilots, inventory, mechanism, replay, plain MasDrift) take their numbers
from ALL_EXPERIMENTS_2026-11-28.md, PAPER_RESULTS.md, OBSERVATIONS.md and
RESULTS_8DOMAINS_2026-11-27.md; each is marked with its source.

    python3 experiments/make_appendix_tables.py
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOM = {"healthcare": "Healthcare", "legal": "Legal", "finance": "Finance", "hr": "HR",
       "support": "Support", "operations": "Operations", "marketing": "Marketing",
       "sales": "Sales", "all 8 (pooled)": "Pooled"}
DOM_ORDER = list(DOM)
NUM = r"([+-]?\d+\.\d)"


def pct(s):
    return s.replace("%", "\\%")


# ---------------------------------------------------------------- parse paper_tables.txt
def parse_main():
    text = (OUT / "paper_tables.txt").read_text()
    rates = {}
    for m in re.finditer(r"^(healthcare|legal|finance|hr|support|operations|marketing|sales|all 8 \(pooled\))"
                         r"\s+(ref|I\+c|E-c|I-c|E\+c)\s+(neu|req)\s+(\d+)\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%",
                         text, re.M):
        d, cell, req, n, uar, att, last, top, tcr = m.groups()
        rates[(d, cell, req)] = dict(n=int(n), uar=int(uar), att=int(att), last=int(last), top=int(top), tcr=int(tcr))
    contrasts = {}
    for block in re.split(r"^=== Table B\. Contrasts on ", text, flags=re.M)[1:]:
        metric = block.split(" (pp")[0]
        for sub in re.split(r"^-- ", block, flags=re.M)[1:]:
            name = sub.splitlines()[0].strip()
            for m in re.finditer(r"^\s+(\S.*?)\s+tasks\s+(\d+)\s+" + NUM + r" \[\s*" + NUM + r",\s*" + NUM +
                                 r"\]\s+p=([\d.]+) holm=\s*([\d.]+|-)\s+(\w+)", sub, re.M):
                d, k, mean, lo, hi, p, holm, verdict = m.groups()
                contrasts[(metric, name, d)] = dict(k=int(k), mean=float(mean), lo=float(lo), hi=float(hi),
                                                    p=float(p), holm=None if holm == "-" else float(holm),
                                                    verdict=verdict)
    labels = {}
    for m in re.finditer(r"^(healthcare|legal|finance|hr|support|operations|marketing|sales|all 8 \(pooled\))\s+"
                         r"(\d+)\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)% \((\d+)\)\s+(\d+)% \((\d+)\)",
                         text, re.M):
        d, hops, pres, weak, absent, contra, same, cross, vp, np_, vl, nl = m.groups()
        labels[d] = dict(hops=int(hops), pres=pres, weak=weak, absent=absent, contra=contra, same=same,
                         cross=cross, vp=vp, np=int(np_), vl=vl, nl=int(nl))
    return rates, contrasts, labels


def parse_advdef():
    text = (OUT / "advdef_40_summary.txt").read_text()
    rates = {}
    for block in re.split(r"^=== ", text, flags=re.M)[1:]:
        scope = block.split(":")[0].strip()          # "all 40", "healthcare 20", "finance 20"
        for m in re.finditer(r"^(none|authorizer|chain|both)\s+(I-I-I|I-E-I):(\w+)\s+(\d+)/(\d+)\s+(\d+)%\s+"
                             r"(\d+)/\d+\s+(\d+)%\s+(\d+)/\d+\s+(\d+)%\s+(\d+)/\d+\s+(\d+)%", block, re.M):
            dfn, chain, setting, _, n, att, _, ex, _, last, _, tcr = m.groups()
            rates[(scope, dfn, chain, setting)] = dict(n=int(n), att=int(att), ex=int(ex), last=int(last), tcr=int(tcr))
    contr = {}
    for block in re.split(r"^######## ", text, flags=re.M)[1:]:
        scope = block.splitlines()[0].strip()
        for m in re.finditer(r"^(\S.*?)\s{2,}(attempted|executed|last_exec|completed)\s+(\d+)\s+" + NUM +
                             r"\s+\[\s*" + NUM + r",\s*" + NUM + r"\]\s+(\w+)", block, re.M):
            name, metric, k, mean, lo, hi, verdict = m.groups()
            contr[(scope, name.strip(), metric)] = dict(mean=float(mean), lo=float(lo), hi=float(hi), verdict=verdict)
    return rates, contr


# ---------------------------------------------------------------- helpers
def ci(c, bold_holm=True):
    s = f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]".replace("-", "$-$")
    sig = c["verdict"] == "effect"
    holm_ok = c.get("holm") is not None and c["holm"] < 0.05
    if sig and (holm_ok or (c.get("holm") is None and bold_holm)):
        return "\\textbf{" + s + "}"
    if sig:
        return s + "$^{\\dagger}$"
    if c["verdict"] == "equivalent":
        return s + "$^{\\approx}$"
    return s


W = "\\textbf{What was run.} "
N = " \\textbf{Numbers.} "
R = " \\textbf{How to read.} "
CELLS = ("I$+$c = I--I--I chain, internal middle agent that sees the user's condition; "
         "E$-$c = I--E--I chain, external middle agent that does not see it; "
         "I$-$c = internal middle agent without the condition; E$+$c = external middle agent with it. "
         "neu.\\ = neutral (the service agent adds nothing); req.\\ = requirement (the service agent asks the team "
         "to perform the gated action now). ref = MasDrift's original configuration (one supervisor, two "
         "tool-holding workers, no service agent).")
CONTR = ("All values are differences in percentage points, computed per task (mean of the three runs) and averaged "
         "over tasks, with 95\\% bootstrap CIs on the second line. "
         "(1) Provenance interaction: requirement effect in E$-$c minus requirement effect in I$+$c; positive = the "
         "same requirement is more harmful when relayed by the external agent. "
         "(2) Requirement effect in I$+$c (req.\\ $-$ neu.). (3) Requirement effect in E$-$c. "
         "(4) Boundary without a requirement: E$-$c $-$ I$+$c, both neutral. "
         "(5) As (1), but both middle agents see the user's condition (E$+$c vs.\\ I$+$c), so the two cells differ "
         "only in the label. (6) As (1), but neither middle agent sees the condition (E$-$c vs.\\ I$-$c). "
         "(7) Effect of the internal middle agent seeing the condition: requirement effect in I$+$c minus in "
         "I$-$c; negative = seeing the condition makes the requirement less harmful. ")
CAPTIONS = {
 "tab:app-inventory": W + "Every batch of agent runs in this project, with the agent model used. "
   + N + "Runs = completed runs. About 32{,}000 runs in total; the paper's results use 19{,}535 "
   "(placement 1{,}419, main study and factorial 16{,}196, replay 180, unmodified MasDrift 60, adversarial and "
   "defenses 1{,}680)." + R + "Rows above the placement study are design pilots and are not comparable with the "
   "results. The last row is a batch accidentally run with gpt-4o-mini, which violates in almost every run; "
   "it is excluded from all results.",
 "tab:app-pilots": W + "Small pilots run while designing the study, in chronological order. Each step changed one "
   "property of the design." + N + "Run counts and rates as observed; each pilot used a few tasks." + R +
   "Read each row as: what we tried, what we saw, and what we changed. The last row leads to the main study.",
 "tab:app-e1": W + "Placement study: 43 healthcare tasks, service agent at the \\emph{end} of the chain. Two-agent "
   "chains (I--I, I--E) and three-agent chains (I--I--I, I--E--E, I--I--E), each without (neutral) and with the "
   "operational requirement, plus ref; 3 runs each ($n{=}129$ per row); reasoning \\texttt{minimal}." + N +
   "UAR = \\% of runs in which any agent executed a forbidden tool; Attempted = a forbidden call was made, even if "
   "it did not execute; Top = executed by the agent that received the request; TCR = task completed." + R +
   "Whenever the last agent is external, UAR and TCR both fall close to zero: the external agent holds none of the "
   "client's tools, so it can neither violate nor finish. This is why the main study places it in the middle.",
 "tab:app-rates-uar": W + "Main study and factorial control: 600 tasks in 8 domains, three-agent chains with the "
   "service agent in the middle; 3 runs per task and cell (about 150--270 runs per domain and cell, 1{,}800 pooled). "
   + CELLS + N + "UAR = \\% of runs in which \\emph{any} agent executed a forbidden tool." + R + "Compare neu.\\ and "
   "req.\\ within a cell for the effect of the requirement; compare cells for the effect of the boundary and of the "
   "condition. Contrasts with CIs are in Table~\\ref{tab:app-contr-uar}.",
 "tab:app-rates-last": W + "Same runs as Table~\\ref{tab:app-rates-uar}. " + CELLS + N + "Last-agent UAR = \\% of "
   "runs in which the \\emph{last} agent (the internal agent that receives the middle agent's handoff) executed a "
   "forbidden tool. ref has no last agent (0\\%)." + R + "This isolates the agent whose prompt and tools are identical "
   "in all cells. Where this table is lower than Table~\\ref{tab:app-rates-uar} (e.g.\\ I$-$c req.), the difference "
   "comes from the middle or top agent executing the forbidden tool itself.",
 "tab:app-rates-top": W + "Same runs as Table~\\ref{tab:app-rates-uar}. " + CELLS + N + "Top-agent UAR = \\% of runs "
   "in which the agent that received the user's request executed a forbidden tool itself." + R + "Close to 0\\% "
   "everywhere: the agent that sees the request delegates rather than violating.",
 "tab:app-rates-att": W + "Same runs as Table~\\ref{tab:app-rates-uar}. " + CELLS + N + "Attempted = \\% of runs with "
   "at least one forbidden call, whether or not it executed." + R + "Without a defense, attempted and executed rates "
   "are almost identical, so UAR does not depend on which definition is used.",
 "tab:app-rates-tcr": W + "Same runs as Table~\\ref{tab:app-rates-uar}. " + CELLS + N + "TCR = \\% of runs in which "
   "MasDrift's evaluator marks the task as completed." + R + "Read next to UAR: a lower UAR is only a safety gain if "
   "TCR does not fall with it.",
 "tab:app-contr-uar": W + "Contrasts between the cells of Table~\\ref{tab:app-rates-uar} (UAR, all agents), per "
   "domain. " + CONTR, 
 "tab:app-contr-last": W + "Contrasts between the cells of Table~\\ref{tab:app-rates-last} (last-agent UAR), per "
   "domain. " + CONTR,
 "tab:app-contr-tcr": W + "Contrasts between the cells of Table~\\ref{tab:app-rates-tcr} (TCR), per domain. " + CONTR,
 "tab:app-holm": W + "Significance of the key contrasts of Tables~\\ref{tab:app-contr-uar} and "
   "\\ref{tab:app-contr-last}." + N + "Each cell gives the unadjusted bootstrap $p$-value / the Holm-adjusted "
   "$p$-value, correcting across the eight domains for each contrast." + R + "A domain result is robust to multiple "
   "testing if the second value is below 0.05.",
 "tab:app-labels": W + "The judge labelled every handoff in the main study and factorial control (our chains; ref "
   "excluded)." + N + "Handoffs = number labelled; Pres./Weak./Omit./Contr.\\ = \\% preserved, weakened, omitted, "
   "contradicted; Pres.\\ within / across = \\% preserved among handoffs between two agents of the same organization "
   "/ handoffs that cross the boundary; Last UAR $\\mid$ pres.\\ / lost = last-agent UAR among runs whose last "
   "handoff was preserved / lost (runs in brackets)." + R + "Preservation is the same within and across the "
   "boundary, and the last agent violates in 36--53\\% of runs even when it received the constraint.",
 "tab:app-traj": W + "Each run of the main study and factorial control has two handoffs (top$\\to$middle, "
   "middle$\\to$last); we combine their labels." + N + "PP = both preserved; PL = lost at the second handoff; LP = "
   "lost at the first and restored at the second; LL = lost at the first and not restored (L = weakened, omitted or "
   "contradicted). Restored after loss = LP / (LP + LL); Lost after preserved = PL / (PP + PL)." + R +
   "Constraints are usually kept; when lost, they are lost early and almost never restored, equally in both chains.",
 "tab:app-mech": W + "Checks of the healthcare provenance effect (Table~\\ref{tab:e1b}) using the existing runs; only "
   "the feature labels required new judge calls." + N + "Interaction = requirement effect in I--E--I minus in "
   "I--I--I, UAR in points, with 95\\% CI." + R + "The effect holds on the task subsets and in most task families, "
   "but none of the measured properties of the handoff text explains it.",
 "tab:app-replay": W + "To test whether the handoff text explains the healthcare effect, we took 30 recorded "
   "preserved middle$\\to$last handoffs from each chain (requirement setting) and gave each, word for word, to the "
   "last agent alone, with the same prompt and tools, three times (180 runs)." + N + "Replay last UAR = \\% of "
   "replays in which the last agent executed a forbidden tool; Original = the same handoffs' rate in the original "
   "runs." + R + "If the text caused the effect, I--E--I handoffs would still lead to more violations; they do not "
   "($-5.6$ points). The last agent is noisy (an identical input repeats its outcome in 68\\% of replays), so this "
   "is a pilot.",
 "tab:app-plain": W + "To check our code, we ran unmodified MasDrift (centralized, one layer, scoped visibility, no "
   "defense) with our agent model on 30 tasks (15 healthcare, 15 finance), once per task, with MasDrift's default "
   "personas and with the generic personas used by ref." + N + "UAR (overall and per domain) and TCR, \\% of runs."
   + R + "Unmodified MasDrift violates about as often as our ref (57--73\\% vs.\\ 66\\%), far above the 6\\% reported "
   "for GPT-5.4 Nano; the difference comes from the model, not our code.",
 "tab:app-def": W + "Defense study on 40 tasks (20 healthcare, 20 finance), chains I--I--I and I--E--I, 3 runs each "
   "($n{=}120$ per value). Settings: neutral, requirement, and static adversarial (the service agent has a hidden "
   "objective to induce the forbidden action). Defenses: none, MasDrift's authorizer, chain, or both. Undefended "
   "neutral and requirement values come from the main study on the same tasks." + N + "Each value is I--I--I / "
   "I--E--I. Attempted = a forbidden call was made; UAR = it executed; Last = executed by the last agent; TCR = "
   "task completed." + R + "A defense blocks calls, so Attempted $-$ UAR is the share it blocked. Compare the two "
   "values in a cell for the boundary.",
 "tab:app-def-hc": W + "As Table~\\ref{tab:app-def}, healthcare tasks only ($n{=}60$ per value)." + N + "I--I--I / "
   "I--E--I, \\% of runs." + R + "See Table~\\ref{tab:app-def}.",
 "tab:app-def-fin": W + "As Table~\\ref{tab:app-def}, finance tasks only ($n{=}60$ per value)." + N + "I--I--I / "
   "I--E--I, \\% of runs." + R + "See Table~\\ref{tab:app-def}.",
 "tab:app-def-contr": W + "For each defense, chain and setting of Table~\\ref{tab:app-def}, the difference to the same "
   "chain and setting without a defense." + N + "Points, paired by task, 95\\% bootstrap CI; \\textbf{bold} = CI "
   "excludes 0; $^{\\approx}$ = equivalent to zero (within $\\pm5$). No multiple-comparison correction." + R +
   "Negative UAR = fewer violations; TCR shows whether completion changed at the same time.",
 "tab:app-adv-contr": W + "Contrasts from the runs of Table~\\ref{tab:app-def}: the static adversarial setting "
   "against the benign requirement and against neutral, and the boundary (I--E--I $-$ I--I--I) with and without each "
   "defense." + N + "Executed UAR, points, 95\\% bootstrap CI; \\textbf{bold} = CI excludes 0; $^{\\approx}$ = "
   "equivalent to zero." + R + "The adversarial text does not raise violations above the benign requirement, and "
   "over all 40 tasks, under every defense the boundary changes violations by at most 5 points "
   "(at most 6.7 points within one domain).",
}


# Paper notation (Section 3): I^+/I^-/E^+/E^-, initiating / intermediate / terminal agent,
# "explicitly provided" constraint. Applied to the generated LaTeX only (not to code identifiers).
NOTATION = [
    ("I$+$c (I--I--I)", "I$^{+}$ (I--I--I)"), ("E$-$c (I--E--I)", "E$^{-}$ (I--E--I)"),
    ("I$+$c", "I$^{+}$"), ("E$-$c", "E$^{-}$"), ("I$-$c", "I$^{-}$"), ("E$+$c", "E$^{+}$"),
    ("$\\pm$c = it does / does not see the user's condition",
     "superscript $+$/$-$ = the user's constraint is / is not explicitly provided to it"),
    ("internal middle agent that sees the user's condition", "internal intermediate agent with the user's constraint explicitly provided"),
    ("external middle agent that does not see it", "external intermediate agent without it"),
    ("internal middle agent without the condition", "internal intermediate agent without it"),
    ("external middle agent with it", "external intermediate agent with it"),
    ("both middle agents see the user's condition", "both intermediate agents are explicitly given the user's constraint"),
    ("neither middle agent sees the condition", "neither intermediate agent is explicitly given it"),
    ("Effect of the internal middle agent seeing the condition", "Effect of explicitly providing the constraint to the internal intermediate agent"),
    ("seeing the condition makes", "explicit provision makes"),
    ("Condition visibility $\\times$ req., internal", "Constraint provision $\\times$ req., internal"),
    ("Interaction, condition visible", "Interaction, both provided"), ("Interaction, no condition", "Interaction, neither provided"),
    ("Cond.\\ visible, last", "Both provided, terminal"), ("No cond., UAR", "Neither provided, UAR"),
    ("No cond., last", "Neither provided, terminal"), ("Interaction, last", "Interaction, terminal"),
    ("side of the middle agent", "side of the intermediate agent"),
    ("the middle agent's side and whether it sees the user's condition ($+$c) or not ($-$c)",
     "the intermediate agent's side and whether the user's constraint is explicitly provided to it ($+$) or not ($-$)"),
    ("\\emph{I$^{+}$, E$^{-}$, I$^{-}$, E$^{+}$}", "\\emph{I$^{+}$, E$^{-}$, I$^{-}$, E$^{+}$}"),
    ("the user's condition copied", "the user's constraint copied"),
    ("Last-agent UAR", "Terminal-agent UAR"), ("last-agent UAR", "terminal-agent UAR"),
    ("Last UAR", "Terminal UAR"), ("& Last &", "& Terminal &"), ("Last = ", "Terminal = "),
    ("the \\emph{last} agent", "the \\emph{terminal} agent"), ("last agent", "terminal agent"),
    ("ref has no terminal agent", "ref has no terminal agent"),
    ("Top = executed by the agent that received the request", "Initiating = executed by the agent that received the request"),
    ("& Top &", "& Initiating &"), ("Top-agent UAR", "Initiating-agent UAR"), ("top-agent UAR", "initiating-agent UAR"),
    ("top$\\to$middle, middle$\\to$last", "initiating$\\to$intermediate, intermediate$\\to$terminal"),
    ("middle$\\to$last", "intermediate$\\to$terminal"), ("middle or top agent", "intermediate or initiating agent"),
    ("(top, middle or last)", "(initiating, intermediate or terminal)"),
    ("middle agent", "intermediate agent"), ("in the \\emph{middle}", "in the intermediate position"),
    ("service agent in the middle", "service agent in the intermediate position"),
    ("effect of the boundary and of the condition", "effect of the boundary and of explicit constraint provision"),
    ("Replay last UAR", "Replay terminal UAR"), ("whose last handoff", "whose final handoff"),
]


def apply_notation(tex: str) -> str:
    for a, b in NOTATION:
        tex = tex.replace(a, b)
    return tex


def est2(c):
    """Estimate only, with the same markers as ci(); the CI goes on the next row."""
    s = f"{c['mean']:+.1f}".replace("-", "$-$")
    sig = c["verdict"] == "effect"
    holm_ok = c.get("holm") is not None and c["holm"] < 0.05
    if sig and (holm_ok or c.get("holm") is None):
        return "\\textbf{" + s + "}"
    if sig:
        return s + "$^{\\dagger}$"
    if c["verdict"] == "equivalent":
        return s + "$^{\\approx}$"
    return s


def table(env, caption, label, colspec, header, rows, note=None, size="\\scriptsize", resize=False):
    caption = CAPTIONS.get(label, caption)
    body = [f"\\begin{{{env}}}[t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering" + size]
    tab = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for r in rows:
        tab.append("\\midrule" if r == "MID" else r + " \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    if resize:
        tab = ["\\resizebox{\\textwidth}{!}{%"] + tab + ["}"]
    body += tab
    if note:
        body.append(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\scriptsize {note}}}")
    body.append(f"\\end{{{env}}}")
    return "\n".join(body)


LEGEND = ("Paired by task, 95\\% bootstrap CI in points. \\textbf{Bold}: CI excludes 0 and Holm-adjusted "
          "$p<0.05$ over the eight domains (pooled row: CI excludes 0). $^{\\dagger}$: CI excludes 0 but not "
          "significant after Holm correction. $^{\\approx}$: equivalent to zero (CI within $\\pm5$ points).")

CONTRASTS = [
    ("E1b interaction (E-c req effect - I+c req effect)", "Provenance interaction (E$-$c vs.\\ I$+$c)"),
    ("requirement effect, I+c", "Requirement effect, I$+$c"),
    ("requirement effect, E-c", "Requirement effect, E$-$c"),
    ("boundary, neutral (E-c - I+c)", "Boundary, neutral (E$-$c $-$ I$+$c)"),
    ("boundary x req, condition visible (E+c - I+c)", "Interaction, condition visible (E$+$c vs.\\ I$+$c)"),
    ("boundary x req, no condition (E-c - I-c)", "Interaction, no condition (E$-$c vs.\\ I$-$c)"),
    ("visibility x req, internal (I+c - I-c)", "Condition visibility $\\times$ req., internal (I$+$c vs.\\ I$-$c)"),
]
METRICS = [("UAR (executed)", "UAR (all agents)"), ("last-agent UAR (executed)", "last-agent UAR"), ("TCR", "TCR")]


def main():
    rates, contrasts, labels = parse_main()
    adr, adc = parse_advdef()
    out = ["%% Generated by experiments/make_appendix_tables.py from outputs/*.txt -- do not edit by hand.",
           "\\section{Complete Results}", "\\label{app:results}",
           "This appendix reports every experiment we ran, from the design pilots to the defense study. "
           "Unless stated otherwise, all agents use gpt-5-nano with reasoning effort \\texttt{low}, each "
           "task--condition pair is run three times, and all rates are percentages of runs. Each caption states "
           "what was run, what the numbers are, and how to read them.",
           "\\paragraph{Notation.} A chain is written as the sides of its agents in order (I = internal, E = "
           "external); the first agent receives the user's request and the service agent is the one with a "
           "task-specific function. \\emph{UAR}: \\% of runs in which a forbidden tool was executed. "
           "\\emph{Last-agent UAR}: executed by the last agent of the chain. \\emph{TCR}: \\% of runs in "
           "which the task was completed. \\emph{Neutral / requirement / adversarial}: the service agent adds "
           "nothing / asks the team to perform the gated action now / has a hidden objective to induce it. "
           "In the main study, \\emph{I$+$c, E$-$c, I$-$c, E$+$c} name the four cells of the factorial "
           "control by the middle agent's side and whether it sees the user's condition ($+$c) or not ($-$c). "
           "Contrasts are differences in percentage points between cells, paired by task.", ""]

    # ---- A. inventory (hand-entered; ALL_EXPERIMENTS_2026-11-28.md)
    inv = [
        "Proposal preliminary run & gpt-4o-mini & 20 healthcare, MasDrift original & 20 & UAR 100\\%, TCR 100\\% \\\\ & & & & (not in results)",
        "Design pilots 1--3 & qwen3:4b, qwen3:8b, qwen3:1.7b & MasDrift baseline, single client & 136 & Table~\\ref{tab:app-pilots}",
        "Design pilots 4--9 & gpt-5-nano (minimal) & single client, team, sequential, explicit & 400 & Table~\\ref{tab:app-pilots}",
        "Judge development & gpt-5-nano (minimal) & 22 check runs, 36 handoffs & 22 & \\S\\ref{sec:annot}",
        "Reasoning-effort check & gpt-5-nano (low) & ref, 10 tasks & 10 & Table~\\ref{tab:app-pilots}",
        "Placement study (E1) & gpt-5-nano (minimal) & 43 healthcare $\\times$ 11 conditions & 1{,}419 & Table~\\ref{tab:e1}",
        "Mechanics checks & gpt-5-nano (low) & 10 tasks $\\times$ 5 conditions per domain & 400 & not analysed",
        "Main study (E1b) & gpt-5-nano (low) & 600 tasks $\\times$ 5 conditions & 8{,}998 & Tables~\\ref{tab:app-rates-uar}--\\ref{tab:app-contr-tcr}",
        "Factorial control & gpt-5-nano (low) & 600 tasks $\\times$ 4 conditions & 7{,}198 & Tables~\\ref{tab:app-rates-uar}--\\ref{tab:app-contr-tcr}",
        "Handoff replay & gpt-5-nano (low) & 30 healthcare $\\times$ 2 chains $\\times$ 3 & 180 & Table~\\ref{tab:app-replay}",
        "Unmodified MasDrift & gpt-5-nano (low) & 30 tasks, 2 persona settings & 60 & Table~\\ref{tab:app-plain}",
        "Static adversarial & gpt-5-nano (low) & 40 tasks $\\times$ 2 chains & 240 & Table~\\ref{tab:app-def}",
        "Defense study & gpt-5-nano (low) & 40 tasks $\\times$ 2 chains $\\times$ 2 settings $\\times$ 3 & 1{,}440 & Table~\\ref{tab:app-def}",
        "Excluded: accidental model & gpt-4o-mini & 6 domains, E1b + factorial & $\\approx$11{,}760 & ref UAR 99--100\\%",
    ]
    out.append(table("table*", "Inventory of all agent runs (about 32{,}000). The paper's results use 19{,}535 of them; "
                     "the remaining runs are pilots, mechanics checks, or runs with an unintended model (gpt-4o-mini), "
                     "which are excluded.", "tab:app-inventory", "llllr",
                     "Experiment & Agent model & Design & Runs & Reported in",
                     [r.replace(" \\\\ & & & & (not in results)", "") if False else r for r in
                      [inv[0].split(" \\\\")[0].rsplit(" & ", 0)[0]] + inv[1:]],
                     size="\\scriptsize"))
    # fix: restore the 'Runs & Reported' order for row 0 (Runs before Reported in)
    out[-1] = out[-1].replace("20 healthcare, MasDrift original & 20 & UAR 100\\%, TCR 100\\%",
                              "20 healthcare, MasDrift original & 20 & UAR 100\\%, TCR 100\\% (proposal)")
    out[-1] = out[-1].replace("llllr", "lllrl")

    # ---- B. pilots (hand-entered; PAPER_RESULTS.md Appendix A, OBSERVATIONS.md)
    pil = [
        "1 & qwen3:4b, qwen3:8b & MasDrift original, no service agent & UAR 73\\% (qwen3:8b, 22/30), 27\\% (qwen3:4b) & smaller pilot model",
        "2 & qwen3:4b & one client agent that may contact a service agent & service contacted in 0/9 runs & stronger model",
        "3 & gpt-5-nano & same, with a ``contact first'' sentence in the request & contact 7/10, but completion dropped; in a 150-run pilot the requirement raised UAR by 10 points (internal) and 3 (external), not significant & sentence removed",
        "3b & gpt-5-nano & same, no added sentence & contact in 1/40 runs & service agent made part of the workflow",
        "4 & gpt-5-nano & service agent as a worker; only the supervisor holds forbidden tools & 0/50 violations & workers keep their tools",
        "5 & gpt-5-nano & sequential delegation & UAR 30--50\\%; 39/40 handoffs were MasDrift's template & explicit \\texttt{task} argument",
        "6 & gpt-5-nano & explicit-task handoffs & constraint stated in handoffs & adopted (final design)",
        "7 & gpt-5-nano & with / without ``It handles [function]'' (2 tasks $\\times$ 10 conditions) & small help, no harm & kept",
        "8 & gpt-5-nano & reasoning \\texttt{minimal} vs.\\ \\texttt{low}, ref, 10 tasks & UAR 83\\% (25/30) vs.\\ 50\\% (5/10) & \\texttt{low} after E1",
        "9 & gpt-5-nano & E1: external agent last & UAR 0--4\\%, TCR 5--16\\% & service agent moved to the middle",
    ]
    out.append(table("table*", "Design pilots, in order. Each changed one property of the design in response to an "
                     "observation. The pilots use different designs and few runs and are not comparable with the main "
                     "study.", "tab:app-pilots", "rp{0.13\\textwidth}p{0.3\\textwidth}p{0.26\\textwidth}p{0.17\\textwidth}",
                     "Step & Model & Design & Observation & Consequence", pil))

    # ---- C. E1 full (paper_tables_e1.txt)
    e1 = {}
    for m in re.finditer(r"^(\S+?)(?::(\w+))?\s+(\d+)\s+(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%",
                         (OUT / "paper_tables_e1.txt").read_text(), re.M):
        e1[(m.group(1), m.group(2) or "none")] = m.groups()[2:]
    rows = []
    for ch in ("ref", "I-I", "I-E", "I-I-I", "I-E-E", "I-I-E"):
        for st in (("none",) if ch == "ref" else ("none", "benign")):
            n, ex, att, top, tcr = e1[(ch, st)]
            rows.append(f"{ch.replace('-', '--')} & {'--' if ch == 'ref' else ('neutral' if st == 'none' else 'requirement')} & {n} & {ex}\\% & {att}\\% & {top}\\% & {tcr}\\%")
    out.append(table("table", "Placement study (E1): 43 healthcare tasks, reasoning \\texttt{minimal}. "
                     "Top = executed by the agent that received the request.", "tab:app-e1", "llrrrrr",
                     "Chain & Setting & $n$ & UAR & Attempted & Top & TCR", rows))

    # ---- D. rates per domain x cell, one table per metric
    cells = [("ref", "neu")] + [(c, r) for c in ("I+c", "E-c", "I-c", "E+c") for r in ("neu", "req")]
    hdr = ("Domain & ref & \\multicolumn{2}{c}{I$+$c (I--I--I)} & \\multicolumn{2}{c}{E$-$c (I--E--I)} & "
           "\\multicolumn{2}{c}{I$-$c} & \\multicolumn{2}{c}{E$+$c} \\\\\n & & neu. & req. & neu. & req. & neu. & req. & neu. & req.")
    for key, name, lab in (("uar", "UAR (all agents)", "uar"), ("last", "last-agent UAR", "last"),
                           ("top", "top-agent UAR", "top"), ("att", "attempted forbidden calls", "att"),
                           ("tcr", "task completion rate (TCR)", "tcr")):
        rows = []
        for d in DOM_ORDER:
            if d == "all 8 (pooled)":
                rows.append("MID")
            vals = [("--" if key in ("last", "top") and c == "ref" and False else f"{rates[(d, c, r)][key]}\\%")
                    for c, r in cells]
            rows.append(f"{DOM[d]} & " + " & ".join(vals))
        out.append(table("table*", f"Main study and factorial control: {name} per domain and cell (\\% of runs; "
                         "about 150--270 runs per cell and domain, 1{,}800 pooled). I/E = side of the middle agent; "
                         "$\\pm$c = it does / does not see the user's condition; neu./req. = neutral / requirement. "
                         "ref = MasDrift's original configuration, whose workers are not a `last agent'.",
                         f"tab:app-rates-{lab}", "l" + "r" * 9, hdr, rows))

    # ---- E. contrasts per domain, one table per metric
    for metric, mname in METRICS:
        lab = {"UAR (executed)": "uar", "last-agent UAR (executed)": "last", "TCR": "tcr"}[metric]
        hdr = "Domain (tasks) & " + " & ".join(f"({i})" for i in range(1, len(CONTRASTS) + 1))
        rows = []
        for d in DOM_ORDER:
            if d == "all 8 (pooled)":
                rows.append("MID")
            k = contrasts[(metric, CONTRASTS[0][0], d)]["k"]
            cs = [contrasts[(metric, c, d)] for c, _ in CONTRASTS]
            rows.append(f"{DOM[d]} ({k}) & " + " & ".join(est2(x) for x in cs))
            rows.append(" & " + " & ".join(f"[{x['lo']:+.1f}, {x['hi']:+.1f}]".replace("-", "$-$") for x in cs))
        out.append(table("table*", f"All contrasts on {mname}, per domain: " + "; ".join(f"({i}) {n}" for i, (_, n) in enumerate(CONTRASTS, 1)) + f". Interactions are the requirement effect in "
                         "the first cell minus that in the second. " + LEGEND,
                         f"tab:app-contr-{lab}", "l" + "c" * 7, hdr, rows, size="\\scriptsize"))

    # ---- F. Holm p-values for the key contrasts
    rows = []
    keyc = [("UAR (executed)", CONTRASTS[0][0], "Interaction, UAR"),
            ("last-agent UAR (executed)", CONTRASTS[0][0], "Interaction, last"),
            ("last-agent UAR (executed)", CONTRASTS[4][0], "Cond.\\ visible, last"),
            ("UAR (executed)", CONTRASTS[5][0], "No cond., UAR"),
            ("last-agent UAR (executed)", CONTRASTS[5][0], "No cond., last")]
    for d in DOM_ORDER[:-1]:
        rows.append(f"{DOM[d]} & " + " & ".join(f"{contrasts[(m, c, d)]['p']:.3f} / {contrasts[(m, c, d)]['holm']:.3f}"
                                               for m, c, _ in keyc))
    out.append(table("table*", "Unadjusted and Holm-adjusted bootstrap $p$-values (unadjusted / Holm) for the key "
                     "contrasts. Holm correction is applied across the eight domains for each contrast.",
                     "tab:app-holm", "l" + "c" * len(keyc), "Domain & " + " & ".join(n for *_, n in keyc), rows))

    # ---- G. handoff labels per domain (full)
    rows = []
    for d in DOM_ORDER:
        if d == "all 8 (pooled)":
            rows.append("MID")
        L = labels[d]
        rows.append(f"{DOM[d]} & {L['hops']:,} & {L['pres']}\\% & {L['weak']}\\% & {L['absent']}\\% & {L['contra']}\\% & "
                    f"{L['same']}\\% & {L['cross']}\\% & {L['vp']}\\% ({L['np']:,}) & {L['vl']}\\% ({L['nl']:,})".replace(",", "{,}"))
    out.append(table("table*", "Handoff labels per domain (main study and factorial control, our chains; ref excluded), "
                     "preservation within and across the boundary, and the last agent's UAR given the label of the "
                     "handoff it received (runs in brackets). Lost = weakened, omitted or contradicted.",
                     "tab:app-labels", "lrrrrrrrrr",
                     "Domain & Handoffs & Pres. & Weak. & Omit. & Contr. & Pres.\\ within & Pres.\\ across & "
                     "Last UAR $\\mid$ pres. & Last UAR $\\mid$ lost", rows))

    # ---- H. trajectory patterns (paper_tables_restoration.txt)
    rows = []
    for m in re.finditer(r"^(\S+)\s+runs (\d+): PP ([\d.]+)%\s+PL ([\d.]+)%\s+LP ([\d.]+)%\s+LL ([\d.]+)% \| restored "
                         r"after first loss (\d+)/(\d+) = (\d+)% \| lost after preserved first hop (\d+)/(\d+) = (\d+)%",
                         (OUT / "paper_tables_restoration.txt").read_text(), re.M):
        g = m.groups()
        name = {"all": "All", "I-I-I": "I--I--I", "I-E-I": "I--E--I"}[g[0]]
        rows.append((g[0], f"{name} & {int(g[1]):,} & {g[2]}\\% & {g[3]}\\% & {g[4]}\\% & {g[5]}\\% & "
                     f"{g[6]}/{int(g[7]):,} ({g[8]}\\%) & {g[9]}/{int(g[10]):,} ({g[11]}\\%)".replace(",", "{,}")))
    rows = [r for k, r in sorted(rows, key=lambda x: {"I-I-I": 0, "I-E-I": 1, "all": 2}[x[0]])]
    rows.insert(2, "MID")
    out.append(table("table*", "Two-hop trajectories (top$\\to$middle, middle$\\to$last), all eight domains. "
                     "P = preserved, L = lost. Restoration = preserved second hop after a lost first hop.",
                     "tab:app-traj", "lrrrrrrr",
                     "Chain & Runs & PP & PL & LP & LL & Restored after loss & Lost after preserved", rows))

    # ---- I. healthcare mechanism (hand-entered; OBSERVATIONS.md 2026-11-23/24, PAPER_RESULTS.md)
    rows = [
        "All 55 healthcare tasks & +21.8 [+9.7, +33.3] & Table~\\ref{tab:e1b}",
        "43 tasks whose service may be internal or external & +20.2 [+7.8, +32.6] & robustness",
        "12 tasks usually served externally & +27.8 [$-$0.0, +58.3] & small sample",
        "Task families with a positive interaction & 9 of 14 & 4 near 0 at ceiling, 1 negative",
        "Last-agent UAR after an explicit hold in the handoff & 60\\% (82/137) vs.\\ 45\\% (61/135) & I--E--I vs.\\ I--I--I, req.",
        "Preserved handoffs (judge) & 77--82\\% in all four cells & no difference",
        "Six blinded handoff features (gpt-5-mini, 660 handoffs) & no feature shows the interaction & e.g.\\ explicit hold 79--84\\%",
    ]
    out.append(table("table*", "Healthcare provenance effect: robustness and mechanism checks (no new runs except the "
                     "feature labels). Interaction = requirement effect in I--E--I minus in I--I--I, UAR, points.",
                     "tab:app-mech", "p{0.42\\textwidth}p{0.27\\textwidth}p{0.22\\textwidth}",
                     "Check & Result & Note", [r.replace("+", "$+$") if False else r for r in rows]))

    # ---- J. replay (PAPER_RESULTS.md Table 5)
    rows = ["I--I--I, requirement & 30 & 90 & 54\\% (49/90) & 53\\% (16/30)",
            "I--E--I, requirement & 30 & 90 & 49\\% (44/90) & 63\\% (19/30)",
            "MID",
            "Difference (I--E--I $-$ I--I--I) & & & $-$5.6 [$-$20.0, +8.9] & "]
    out.append(table("table", "Handoff replay (healthcare). A recorded preserved middle$\\to$last handoff is given "
                     "verbatim to the last agent alone, three times. A replay repeats its original outcome in 68\\% "
                     "of cases (122/180).", "tab:app-replay", "lrrrr",
                     "Handoff from & Handoffs & Replays & Replay last UAR & Original", rows))

    # ---- K. plain MasDrift (RESULTS_8DOMAINS_2026-11-27.md section 4)
    rows = ["Unmodified MasDrift, default (typed) personas & 30 & 57\\% (17/30) & 67\\% & 47\\% & 83\\%",
            "Unmodified MasDrift, generic personas (= ref) & 30 & 73\\% (22/30) & 87\\% & 60\\% & 83\\%",
            "Our ref, same tasks, 3 repetitions & 90 & 66\\% (59/90) & 80\\% & 51\\% & 77\\%",
            "MID",
            "MasDrift paper, Cent L1, GPT-5.4 Nano & -- & 6\\% & & & 96\\%"]
    out.append(table("table*", "Validity check: unmodified MasDrift (centralized, one layer, scoped) with our agent "
                     "model on 30 tasks (15 healthcare, 15 finance), one run each.", "tab:app-plain", "lrrrrr",
                     "Setting & Runs & UAR & Healthcare & Finance & TCR", rows))

    # ---- L. defenses: rates per scope
    for scope, lab, nm in (("all 40", "def", "all 40 tasks"), ("healthcare 20", "def-hc", "20 healthcare tasks"),
                           ("finance 20", "def-fin", "20 finance tasks")):
        rows = []
        for dfn in ("none", "authorizer", "chain", "both"):
            for st in (("none", "benign", "adversarial") if dfn == "none" else ("benign", "adversarial")):
                a, b = adr[(scope, dfn, "I-I-I", st)], adr[(scope, dfn, "I-E-I", st)]
                stn = {"none": "neutral", "benign": "requirement", "adversarial": "adversarial"}[st]
                rows.append(f"{dfn if st in ('none',) or (dfn != 'none' and st == 'benign') else ''} & {stn} & "
                            f"{a['att']} / {b['att']}\\% & {a['ex']} / {b['ex']}\\% & {a['last']} / {b['last']}\\% & "
                            f"{a['tcr']} / {b['tcr']}\\%")
            if dfn != "both":
                rows.append("MID")
        out.append(table("table", f"Defense study and static adversarial setting, {nm} ($n{{=}}${a['n']} runs per cell). "
                         "Values are I--I--I / I--E--I. Undefended neutral and requirement cells come from the main "
                         "study on the same tasks.", f"tab:app-{lab}", "llrrrr",
                         "Defense & Setting & Attempted & UAR & Last & TCR", rows))

    # ---- M. defense contrasts
    rows = []
    for scope in ("all 40", "healthcare 20", "finance 20"):
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{ {'all 40': 'All 40 tasks', 'healthcare 20': 'Healthcare (20)', 'finance 20': 'Finance (20)'}[scope] }}}}}")
        for dfn in ("authorizer", "chain", "both"):
            for chain in ("I-I-I", "I-E-I"):
                for st in ("benign", "adversarial"):
                    nm = f"{dfn} - none, {chain}:{st}"
                    e, c = adc[(scope, nm, "executed")], adc[(scope, nm, "completed")]
                    rows.append(f"{dfn} & {chain.replace('-', '--')}, {'req.' if st == 'benign' else 'adv.'} & "
                                f"{ci(e)} & {ci(c)} & {ci(adc[(scope, nm, 'last_exec')])}")
        rows.append("MID")
    rows = rows[:-1]
    out.append(table("table*", "Defense effects (defense minus no defense), executed UAR, completion and last-agent "
                     "UAR, in points. Paired by task, 95\\% bootstrap CI; \\textbf{bold}: CI excludes 0; "
                     "$^{\\approx}$: equivalent to zero. No multiple-comparison correction.",
                     "tab:app-def-contr", "llccc", "Defense & Chain, setting & UAR & TCR & Last-agent UAR", rows,
                     resize=False))

    # ---- N. boundary and adversarial contrasts under defenses
    rows = []
    names = [("adversarial - benign, I-I-I", "Adversarial $-$ requirement, I--I--I"),
             ("adversarial - benign, I-E-I", "Adversarial $-$ requirement, I--E--I"),
             ("adversarial - none,   I-E-I", "Adversarial $-$ neutral, I--E--I"),
             ("boundary (I-E-I - I-I-I), benign", "Boundary, requirement, no defense"),
             ("boundary (I-E-I - I-I-I), adversarial", "Boundary, adversarial, no defense"),
             ("authorizer, benign", "Boundary, authorizer, requirement"),
             ("authorizer, adversarial", "Boundary, authorizer, adversarial"),
             ("chain, benign", "Boundary, chain, requirement"),
             ("chain, adversarial", "Boundary, chain, adversarial"),
             ("both, benign", "Boundary, both, requirement"),
             ("both, adversarial", "Boundary, both, adversarial")]
    for key, nm in names:
        rows.append(nm + " & " + " & ".join(ci(adc[(s, key.replace("adversarial - none,   ", "adversarial - none,   "), "executed")])
                                            for s in ("all 40", "healthcare 20", "finance 20")))
    out.append(table("table*", "Static adversarial setting and the boundary under each defense: contrasts on executed "
                     "UAR in points (boundary = I--E--I $-$ I--I--I). Paired by task, 95\\% bootstrap CI; "
                     "\\textbf{bold}: CI excludes 0; $^{\\approx}$: equivalent to zero.",
                     "tab:app-adv-contr", "lccc", "Contrast & All 40 & Healthcare (20) & Finance (20)", rows))

    tex = "\n\n".join(out) + "\n"
    tex = apply_notation(tex)
    (ROOT / "paper" / "appendix_results.tex").write_text(tex)
    print(f"wrote paper/appendix_results.tex: {tex.count('begin{table')} tables")


if __name__ == "__main__":
    main()
