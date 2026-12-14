"""Interaction Delta_TB(0,0) (I- vs E-) for aggregate and terminal-agent UAR, GPT-5-nano and Qwen3-8B, with 95% CIs.
Paper style: no title, no gridlines, axes with titles; shaded band = +-5-point equivalence margin.
Values: Appendix Table tab:qwen (Qwen3-8B domain-weighted).
    python3 paper_figures/figure_interaction.py -> paper_figures/output/figure_interaction.{pdf,png,svg}
"""
from common import BLUE, INK, LINE, MUT, SANS, render

AGG, BAND = "#4A5058", "#ECEEF1"
MODELS = ["GPT-5-nano", "Qwen3-8B"]
D = [((-14.2, -18.6, -9.9), (1.9, -2.3, 6.1)),
     ((13.4, 8.4, 18.6), (1.6, -2.2, 5.4))]
W, H = 250, 150
X0, X1, Y0, Y1 = 34, W - 6, H - 26, 16     # Y0 = pixel of -20, Y1 = pixel of +20
S = []
w = S.append


def T(x, y, s, size=7.2, anchor="middle", weight="normal", fill=INK, rot=None):
    tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
    w(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{s}</text>')


def ya(v): return Y0 - (Y0 - Y1) * (v + 20) / 40


def num(v): return f"{v:+.1f}".replace("-", "−")


w(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}">')
w(f'<rect x="{X0}" y="{ya(5):.1f}" width="{X1 - X0}" height="{ya(-5) - ya(5):.1f}" fill="{BAND}"/>')
w(f'<line x1="{X0}" y1="{ya(0):.1f}" x2="{X1}" y2="{ya(0):.1f}" stroke="{LINE}" stroke-width="0.7" stroke-dasharray="3 2"/>')
for v in (-20, -10, 0, 10, 20):
    w(f'<line x1="{X0 - 2.5}" y1="{ya(v):.1f}" x2="{X0}" y2="{ya(v):.1f}" stroke="{LINE}" stroke-width="0.7"/>')
    T(X0 - 4, ya(v) + 2.6, num(v).replace(".0", "") if v else "0", 7.2, "end", fill=MUT)
gw = (X1 - X0) / 2
for i, (agg, term) in enumerate(D):
    cx = X0 + gw * (i + 0.5)
    for (e, lo, hi), col, dx, square in ((agg, AGG, -18, False), (term, BLUE, 18, True)):
        x = cx + dx
        w(f'<line x1="{x:.1f}" y1="{ya(lo):.1f}" x2="{x:.1f}" y2="{ya(hi):.1f}" stroke="{col}" stroke-width="1.1"/>')
        for yv in (lo, hi):
            w(f'<line x1="{x - 3:.1f}" y1="{ya(yv):.1f}" x2="{x + 3:.1f}" y2="{ya(yv):.1f}" stroke="{col}" stroke-width="1.1"/>')
        if square:
            w(f'<rect x="{x - 2.8:.1f}" y="{ya(e) - 2.8:.1f}" width="5.6" height="5.6" fill="{col}"/>')
        else:
            w(f'<circle cx="{x:.1f}" cy="{ya(e):.1f}" r="3.1" fill="{col}"/>')
        T(x + 6, ya(e) + 2.6, num(e), 7.2, "start", "700", INK)
    w(f'<line x1="{cx:.1f}" y1="{Y0}" x2="{cx:.1f}" y2="{Y0 + 2.5}" stroke="{LINE}" stroke-width="0.7"/>')
    T(cx, Y0 + 11, MODELS[i], 7.6)
w(f'<line x1="{X0}" y1="{Y1 - 4}" x2="{X0}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
w(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
T(9, (Y0 + Y1) / 2, "Interaction contrast (points)", 7.4, rot=-90)
T((X0 + X1) / 2, H - 2.5, "Model", 7.6)
lx = X0 + 46
w(f'<circle cx="{lx}" cy="{6}" r="3" fill="{AGG}"/>')
T(lx + 6, 8.6, "Aggregate UAR", 7.0, "start", fill=MUT)
lx += 74
w(f'<rect x="{lx - 2.8}" y="{3.2}" width="5.6" height="5.6" fill="{BLUE}"/>')
T(lx + 6, 8.6, "Terminal-agent UAR", 7.0, "start", fill=MUT)
w("</svg>")
render("\n".join(S), "figure_interaction", W, H)
