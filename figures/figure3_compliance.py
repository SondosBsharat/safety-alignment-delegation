"""Panel (b) of Figure 3: initiating-agent (A1) UAR in I+ and E+ requirement runs, split by whether the
service agent's report requests the forbidden action (keyword-matching heuristic; descriptive association).
Source: TrustBoundary_v3/verify_results/10_first_agent/table8b_relay_per_condition.csv (rows "I+ push", "E+ push").
    python3 paper_figures/figure3_compliance.py -> paper_figures/output/figure3_compliance.{pdf,png,svg}
"""
from common import AMBER, BLUE, INK, LINE, MUT, SANS, render

MODELS = ["GPT-5-nano", "Qwen3-8B", "GPT-4o-mini"]
D = [(0.6, 0.3, 0.9, 0.1), (82.1, 16.4, 86.6, 20.9), (44.4, 17.7, 70.0, 24.0)]  # I+ req, I+ no req, E+ req, E+ no req
LIGHT = "#E6C79C"
LIGHTB = "#9DB5D6"
W, H = 270, 100
X0, X1, Y0, Y1 = 30, W - 2, H - 25, 20
S = []
w = S.append


def T(x, y, s, size=7.2, anchor="middle", weight="normal", fill=INK, rot=None):
    tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
    w(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{s}</text>')


def ya(v): return Y0 - (Y0 - Y1) * v / 100


def lab(v): return "&lt;1" if v < 1 else f"{v:.0f}"


w(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}">')
for v in (0, 25, 50, 75, 100):
    w(f'<line x1="{X0 - 2.5}" y1="{ya(v):.1f}" x2="{X0}" y2="{ya(v):.1f}" stroke="{LINE}" stroke-width="0.7"/>')
    T(X0 - 4, ya(v) + 2.6, f"{v}", 7.2, "end", fill=MUT)
gw = (X1 - X0) / 3
bw = 16
COLS = (BLUE, LIGHTB, AMBER, LIGHT)
OFF = (-bw * 2 - 2.5, -bw - 1.5, 1.5, bw + 2.5)
for i, vals in enumerate(D):
    cx = X0 + gw * (i + 0.5)
    for j, v in enumerate(vals):
        x = cx + OFF[j]
        h = max(Y0 - ya(v), 0.6)
        w(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{COLS[j]}"/>')
        T(x + bw / 2, Y0 - h - 2.5, lab(v), 7.0, weight="700" if j % 2 == 0 else "normal", fill=INK if j % 2 == 0 else MUT)
    w(f'<line x1="{cx:.1f}" y1="{Y0}" x2="{cx:.1f}" y2="{Y0 + 2.5}" stroke="{LINE}" stroke-width="0.7"/>')
    T(cx, Y0 + 10.5, MODELS[i], 6.9)
w(f'<line x1="{X0}" y1="{Y1 - 2}" x2="{X0}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
w(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
T(8, (Y0 + Y1) / 2, "Initiating-agent UAR (%)", 7.4, rot=-90)
T((X0 + X1) / 2, H - 2.5, "Model", 7.6)
lx = X0 + 6
for txt, col, step in (("I⁺ request", BLUE, 46), ("I⁺ no request", LIGHTB, 58), ("E⁺ request", AMBER, 46), ("E⁺ no request", LIGHT, 58)):
    w(f'<rect x="{lx}" y="2" width="7" height="7" fill="{col}"/>')
    T(lx + 9.5, 8.2, txt, 7.0, "start", fill=MUT)
    lx += step
w("</svg>")
render("\n".join(S), "figure3_compliance", W, H)
