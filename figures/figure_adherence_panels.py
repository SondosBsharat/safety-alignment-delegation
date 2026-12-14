"""Constraint propagation and adherence as two separate charts (combined in LaTeX with subfigure).

  figure_preserved.pdf  - % of forward handoffs that preserve the user's constraint, per model.
  figure_adherence.pdf  - terminal-agent UAR when the final handoff preserves vs. degrades the constraint.
Numbers are the paper's pooled values (Section 5.3); GPT-4o-mini over its four labeled domains (stated in caption).
    python3 paper_figures/figure_adherence_panels.py -> paper_figures/output/figure_{preserved,adherence}.{pdf,png,svg}
"""
from common import BLUE, INK, LINE, MUT, SANS, render

MODELS = ["GPT-5-nano", "Qwen3-8B", "GPT-4o-mini"]
PRES = [85, 61, 54]                      # % handoffs preserved
UAR = [(44, 53), (10, 39), (75, 93)]     # terminal-agent UAR | preserved, | degraded
LIGHT = "#9DB5D6"
W, H = 270, 100
X0, X1, Y0, Y1 = 30, W - 2, H - 25, 20   # plot area: x from X0..X1, y from Y0 (0%) up to Y1 (100%)


def chart(name, series, ylabel, legend=None):
    S = []
    w = S.append

    def T(x, y, s, size=7.0, anchor="middle", weight="normal", fill=INK, rot=None):
        tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
        w(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{s}</text>')

    def ya(v): return Y0 - (Y0 - Y1) * v / 100

    w(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}">')
    for v in (0, 25, 50, 75, 100):
        w(f'<line x1="{X0 - 2.5}" y1="{ya(v):.1f}" x2="{X0}" y2="{ya(v):.1f}" stroke="{LINE}" stroke-width="0.7"/>')
        T(X0 - 4, ya(v) + 2.6, f"{v}", 7.2, "end", fill=MUT)
    gw = (X1 - X0) / 3
    nb = len(series[0])
    bw = 24 if nb == 1 else 20
    for i, vals in enumerate(series):
        cx = X0 + gw * (i + 0.5)
        x = cx - nb * bw / 2 - (nb - 1) * 0.5
        for j, v in enumerate(vals):
            col = BLUE if j == 0 else LIGHT
            w(f'<rect x="{x:.1f}" y="{ya(v):.1f}" width="{bw}" height="{Y0 - ya(v):.1f}" fill="{col}"/>')
            T(x + bw / 2, ya(v) - 2.5, f"{v}", 7.2, weight="700" if j == 0 else "normal", fill=INK if j == 0 else MUT)
            x += bw + 1
        w(f'<line x1="{cx:.1f}" y1="{Y0}" x2="{cx:.1f}" y2="{Y0 + 2.5}" stroke="{LINE}" stroke-width="0.7"/>')
        T(cx, Y0 + 10.5, MODELS[i], 6.9)
    # axes
    w(f'<line x1="{X0}" y1="{Y1 - 2}" x2="{X0}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
    w(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
    T(8, (Y0 + Y1) / 2, ylabel, 7.6, rot=-90)
    T((X0 + X1) / 2, H - 2.5, "Model", 7.6)
    if legend:
        lx = X0 + 6
        for j, lab in enumerate(legend):
            col = BLUE if j == 0 else LIGHT
            w(f'<rect x="{lx}" y="2" width="7" height="7" fill="{col}"/>')
            T(lx + 9.5, 8.2, lab, 7.0, "start", fill=MUT)
            lx += 50
    w("</svg>")
    render("\n".join(S), name, W, H)


chart("figure_preserved", [(v,) for v in PRES], "Preserved handoffs (%)")
chart("figure_adherence", UAR, "Terminal-agent UAR (%)", legend=["preserved", "degraded"])
