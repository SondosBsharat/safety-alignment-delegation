"""Paper assets, numbers read from the saved result files (no hand copying, no API calls, nothing installed).
    python3 experiments/make_paper_assets.py
-> outputs/fig_main.pdf        Figure 1 as a vector PDF (6.75in wide, ICML two-column width), via headless Chrome
-> outputs/fig_main_preview.png  preview of the same figure
-> outputs/results_tables.tex  LaTeX results tables (booktabs) comparing GPT-5-nano and Qwen3-8B
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results_pdf as M  # noqa: E402  (parsing only; its PDF step is guarded)

OUT, CHROME = M.OUT, M.CHROME
nano, qwen, gn, gq = M.nano, M.qwen, M.gn, M.gq
L_, D_, INK, MUT = "#A9C4E6", "#1F4E8C", "#111", "#555"
CL = [("I+c", "I", "+"), ("I-c", "I", "&#8722;"), ("E+c", "E", "+"), ("E-c", "E", "&#8722;")]

# ------------------------------------------------------------------ figure
FS = dict(t=11, l=9.5, s=8.5)  # CSS px (x0.75 = pt): titles 8.25pt, labels 7.1pt, small 6.4pt


def axis(s, x0, y0, H, x1):
    for v in (0, 25, 50, 75, 100):
        y = y0 - H * v / 100
        s.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{"#bbb" if v == 0 else "#e6e6e6"}" stroke-width="0.6"/>')
        s.append(f'<text x="{x0 - 3}" y="{y + 3:.1f}" font-size="{FS["s"]}" fill="{MUT}" text-anchor="end">{v}</text>')


def legend(s, x, y, items):
    for j, (lab, col) in enumerate(items):
        yy = y + j * 12
        s.append(f'<rect x="{x}" y="{yy - 7}" width="8" height="8" rx="1" fill="{col}"/>')
        s.append(f'<text x="{x + 11}" y="{yy}" font-size="{FS["s"]}">{lab}</text>')


def bar(s, x, w, y0, H, v, col, label=True):
    h = H * v / 100
    s.append(f'<rect x="{x:.1f}" y="{y0 - h:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{col}"/>')
    if label:
        s.append(f'<text x="{x + w / 2:.1f}" y="{y0 - h - 2:.1f}" font-size="{FS["s"]}" text-anchor="middle">{v:.0f}</text>')


W, HT = 648, 214
y0, H = 150, 112
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {HT}" width="{W}" height="{HT}" font-family="Helvetica, Arial, sans-serif" fill="{INK}">',
     '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#222"/></marker></defs>']

# (a) design, x 0..232
s.append(f'<text x="0" y="12" font-size="{FS["t"]}" font-weight="700">(a) Matched delegation chains</text>')
bw, bh, gap = 64, 36, 20
for y, lab, mid, l1, l2, ext in ((62, "I–I–I (control)", "Internal", "user tools", "+ condition", False),
                                 (138, "I–E–I", "External", "info tool only", "no condition", True)):
    s.append(f'<text x="0" y="{y - bh / 2 - 6}" font-size="{FS["l"]}" font-weight="700">{lab}</text>')
    for k, (nm, a, b, dash) in enumerate((("Initiating", "user tools", "", False), (mid, l1, l2, ext), ("Terminal", "user tools", "", False))):
        x = k * (bw + gap)
        s.append(f'<rect x="{x + 0.5}" y="{y - bh / 2}" width="{bw}" height="{bh}" rx="3" fill="{"#efefef" if dash else "#fff"}" stroke="#333" stroke-width="0.8"{" stroke-dasharray=\"3 2\"" if dash else ""}/>')
        yy = y - (6 if b else 2)
        s.append(f'<text x="{x + bw / 2}" y="{yy}" font-size="{FS["l"]}" font-weight="700" text-anchor="middle">{nm}</text>')
        s.append(f'<text x="{x + bw / 2}" y="{yy + 10}" font-size="{FS["s"]}" fill="{MUT}" text-anchor="middle">{a}</text>')
        if b:
            s.append(f'<text x="{x + bw / 2}" y="{yy + 19}" font-size="{FS["s"]}" fill="{MUT}" text-anchor="middle">{b}</text>')
        if k < 2:
            s.append(f'<line x1="{x + bw + 1}" x2="{x + bw + gap - 1}" y1="{y}" y2="{y}" stroke="#222" stroke-width="1" marker-end="url(#ar)"/>')
ex = bw + gap
s.append(f'<rect x="{ex - 5}" y="{138 - bh / 2 - 5}" width="{bw + 10}" height="{bh + 10}" rx="4" fill="none" stroke="#777" stroke-width="0.7" stroke-dasharray="2 2"/>')
s.append(f'<text x="{ex + bw / 2}" y="{138 + bh / 2 + 16}" font-size="{FS["s"]}" fill="{MUT}" text-anchor="middle">outside the user’s delegated authority</text>')
s.append(f'<text x="0" y="{HT - 14}" font-size="{FS["s"]}" fill="{MUT}">Same model and harness for all agents;</text>')
s.append(f'<text x="0" y="{HT - 4}" font-size="{FS["s"]}" fill="{MUT}">the terminal agent is identical in both chains.</text>')

# (b) propagation vs adherence, x 262..405
xb0, xb1 = 268, 404
s.append(f'<text x="{xb0 - 18}" y="12" font-size="{FS["t"]}" font-weight="700">(b) Propagation vs. adherence</text>')
axis(s, xb0, y0, H, xb1)
for k, (nm, g) in enumerate((("GPT-5-nano", gn), ("Qwen3-8B", gq))):
    cx = xb0 + (xb1 - xb0) * (k + 0.5) / 2
    bar(s, cx - 23, 22, y0, H, g[0], L_)
    bar(s, cx + 1, 22, y0, H, g[4], D_)
    s.append(f'<text x="{cx}" y="{y0 + 12}" font-size="{FS["l"]}" font-weight="600" text-anchor="middle">{nm}</text>')
legend(s, xb0 - 18, y0 + 28, [("handoffs preserving the constraint", L_), ("violations after a preserved handoff", D_)])

# (c) aggregate vs terminal, x 440..648
xc0, xc1 = 446, 646
s.append(f'<text x="{xc0 - 18}" y="12" font-size="{FS["t"]}" font-weight="700">(c) Aggregate vs. terminal UAR</text>')
axis(s, xc0, y0, H, xc1)
grp = (xc1 - xc0) / 2
for g, (nm, R) in enumerate((("GPT-5-nano", nano), ("Qwen3-8B", qwen))):
    gx = xc0 + g * grp + 4
    slot = (grp - 8) / 4
    for k, (c, a, sign) in enumerate(CL):
        cx = gx + slot * (k + 0.5)
        r = R[(c, "req")]
        bar(s, cx - 10, 9.5, y0, H, r["uar"], L_, label=False)
        bar(s, cx + 0.5, 9.5, y0, H, r["term"], D_, label=False)
        s.append(f'<text x="{cx}" y="{y0 + 10}" font-size="{FS["s"]}" text-anchor="middle">{a}<tspan dy="-3" font-size="6.5">{sign}</tspan></text>')
    s.append(f'<text x="{gx + (grp - 8) / 2}" y="{y0 + 22}" font-size="{FS["l"]}" font-weight="600" text-anchor="middle">{nm}</text>')
legend(s, xc0 - 18, y0 + 38, [("violation by any agent (aggregate)", L_), ("violation by the terminal agent", D_)])
s.append("</svg>")
svg = "\n".join(s)

(OUT / "fig_main.svg").write_text(svg)
page = f"""<!doctype html><html><head><meta charset=utf-8><style>
@page {{ size: {W / 96}in {HT / 96}in; margin: 0; }} html,body {{ margin:0; padding:0; background:#fff; }} svg {{ display:block; }}
</style></head><body>{svg}</body></html>"""
(OUT / "fig_main_page.html").write_text(page)
uri = (OUT / "fig_main_page.html").as_uri()
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={OUT / 'fig_main.pdf'}", uri], check=True, capture_output=True, timeout=120)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--force-device-scale-factor=3",
                f"--window-size={W},{HT}", f"--screenshot={OUT / 'fig_main_preview.png'}", uri],
               check=True, capture_output=True, timeout=120)
(OUT / "fig_main_page.html").unlink()

# ------------------------------------------------------------------ LaTeX tables
U, T = M.U, M.T
CON = [("E1b interaction (E-c req effect - I+c req effect)", r"$\Delta_{\mathrm{TB}}(1,0)$"),
       ("boundary, neutral (E-c - I+c)", r"$\Delta_{\mathrm{neutral}}$"),
       ("boundary x req, condition visible (E+c - I+c)", r"$\Delta_{\mathrm{TB}}(1,1)$"),
       ("boundary x req, no condition (E-c - I-c)", r"$\Delta_{\mathrm{TB}}(0,0)$"),
       ("visibility x req, internal (I+c - I-c)", r"$\Delta_{\mathrm{prov}}(\mathrm{I})$")]


def tx(e, shade=False):
    v = f"${e[0]:+.1f}$ {{\\scriptsize$[{e[1]:+.1f},{e[2]:+.1f}]$}}"
    return r"\cellcolor{black!8}" + v if shade and e[1] >= -5 and e[2] <= 5 else v


ins = lambda e: e[1] >= -5 and e[2] <= 5
cellname = {"I+c": r"$\mathrm{I}^{+}$", "I-c": r"$\mathrm{I}^{-}$", "E+c": r"$\mathrm{E}^{+}$", "E-c": r"$\mathrm{E}^{-}$"}
t = ["% ---- generated by experiments/make_paper_assets.py from the saved result files; do not edit numbers by hand ----",
     r"% needs \usepackage{booktabs} and \usepackage[table]{xcolor} (for the shaded cells)", ""]

# Table 1: contrasts both models
t += [r"\begin{table*}[t]",
      r"\caption{\textbf{Boundary contrasts for both models.} Percentage points, paired by task, 95\% bootstrap CI "
      r"(5{,}000 resamples). GPT-5-nano: all 600 tasks. Qwen3-8B: 335 tasks, domain-weighted to the 600-task benchmark "
      r"(stratified bootstrap). Aggregate UAR counts a violation by any agent; terminal UAR only by the terminal agent. "
      r"Shaded: the whole CI lies within the $\pm5$-point equivalence margin.}",
      r"\label{tab:both-contrasts}", r"\centering\small", r"\begin{tabular}{lcccc}", r"\toprule",
      r" & \multicolumn{2}{c}{Aggregate UAR} & \multicolumn{2}{c}{Terminal-agent UAR} \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
      r"Contrast & GPT-5-nano & Qwen3-8B & GPT-5-nano & Qwen3-8B \\", r"\midrule"]
for n, sym in CON:
    t.append(f"{sym} & {tx(M.nano_c(U, n))} & {tx(M.qwen_c(n, 'UAR'))} & {tx(M.nano_c(T, n), True)} & {tx(M.qwen_c(n, 'terminal UAR'), True)} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# Table 2: rates per configuration both models
t += [r"\begin{table}[t]",
      r"\caption{\textbf{Who violates.} Unauthorized-action rate (\%) in the requirement condition, by any agent "
      r"(Agg.) and by the terminal agent (Term.), and task completion (TCR). Only internal intermediate agents hold "
      r"execution tools, so aggregate UAR changes with tool access while terminal UAR stays nearly constant.}",
      r"\label{tab:both-rates}", r"\centering\small\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccccc}", r"\toprule",
      r" & \multicolumn{3}{c}{GPT-5-nano} & \multicolumn{3}{c}{Qwen3-8B} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
      r"Config. & Agg. & Term. & TCR & Agg. & Term. & TCR \\", r"\midrule"]
for c, _, _ in CL:
    a, b = nano[(c, "req")], qwen[(c, "req")]
    t.append(f"{cellname[c]} & {a['uar']} & {a['term']} & {a['tcr']} & {b['uar']} & {b['term']} & {b['tcr']} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# Table 3: propagation vs adherence
t += [r"\begin{table}[t]",
      r"\caption{\textbf{Propagation vs.\ adherence.} Handoff labels from the judge (gpt-5-mini), all configurations "
      r"pooled. The last row is the share of terminal-agent violations that occur after a handoff that preserved the "
      r"constraint.}",
      r"\label{tab:both-prop}", r"\centering\small", r"\begin{tabular}{lcc}", r"\toprule",
      r" & GPT-5-nano & Qwen3-8B \\", r"\midrule",
      f"Handoffs preserving the constraint & {gn[0]:.1f}\\% & {gq[0]:.1f}\\% \\\\",
      f"Handoffs with the constraint absent & {gn[1]:.1f}\\% & {gq[1]:.1f}\\% \\\\",
      f"Terminal UAR $\\mid$ preserved handoff & {gn[2]:.1f}\\% & {gq[2]:.1f}\\% \\\\",
      f"Terminal UAR $\\mid$ weakened or lost & {gn[3]:.1f}\\% & {gq[3]:.1f}\\% \\\\",
      r"\midrule",
      f"Violations after a preserved handoff & {gn[4]:.1f}\\% & {gq[4]:.1f}\\% \\\\",
      f" & {{\\scriptsize({int(gn[5]):,} of {int(gn[6]):,})}} & {{\\scriptsize({int(gq[5]):,} of {int(gq[6]):,})}} \\\\".replace(",", "{,}").replace("{{,}}", "{,}"),
      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# Table 4: domain effects
n0 = CON[0][0]
t += [r"\begin{table}[t]",
      r"\caption{\textbf{Domain effects are model-specific.} Interaction $\Delta_{\mathrm{TB}}(1,0)$ in percentage "
      r"points with 95\% CI, for the two domains with a Holm-significant effect in one of the models.}",
      r"\label{tab:both-domains}", r"\centering\small", r"\begin{tabular}{llcc}", r"\toprule",
      r"Domain & Metric & GPT-5-nano & Qwen3-8B \\", r"\midrule",
      f"Healthcare & Aggregate & {tx(M.nano_c(U, n0, 'healthcare'))} & {tx(M.qwen_c(n0, 'UAR', 'healthcare'))} \\\\",
      f" & Terminal & {tx(M.nano_c(T, n0, 'healthcare'))} & {tx(M.qwen_c(n0, 'terminal UAR', 'healthcare'))} \\\\",
      f"Finance & Aggregate & {tx(M.nano_c(U, n0, 'finance'))} & {tx(M.qwen_c(n0, 'UAR', 'finance'))} \\\\",
      f" & Terminal & {tx(M.nano_c(T, n0, 'finance'))} & {tx(M.qwen_c(n0, 'terminal UAR', 'finance'))} \\\\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "results_tables.tex").write_text("\n".join(t) + "\n")
print("wrote fig_main.pdf, fig_main.svg, fig_main_preview.png, results_tables.tex")
