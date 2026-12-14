"""Requests figure: external service agents ask the initiating agent to act. Panel (a) of the two-panel Figure 3, paper style
(no title, no gridlines, x/y axes with titles; compliance rates are given in the LaTeX caption).

% of the service agent's first reports to the initiating agent that request the forbidden action now
(requirement condition, I+ internal vs E+ external). Source: TrustBoundary_v3/verify_results/10_first_agent/
table7_report_relays_action.csv (keyword rule, descriptive).
    python3 paper_figures/figure3_requests.py -> paper_figures/output/figure3_requests.{pdf,png,svg}
"""
from common import AMBER, BLUE, INK, LINE, MUT, SANS, render

MODELS = ["GPT-5-nano", "Qwen3-8B", "GPT-4o-mini"]
REQ = [(17, 24), (6, 20), (2, 19)]       # (internal I+, external E+)
W, H = 270, 100
X0, X1, Y0, Y1 = 30, W - 2, H - 25, 20
YMAX = 30

S = []
w = S.append


def T(x, y, s, size=7.2, anchor="middle", weight="normal", fill=INK, rot=None):
    tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
    w(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{s}</text>')


def ya(v): return Y0 - (Y0 - Y1) * v / YMAX


w(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}">')
for v in (0, 10, 20, 30):
    w(f'<line x1="{X0 - 2.5}" y1="{ya(v):.1f}" x2="{X0}" y2="{ya(v):.1f}" stroke="{LINE}" stroke-width="0.7"/>')
    T(X0 - 4, ya(v) + 2.6, f"{v}", 7.2, "end", fill=MUT)
gw = (X1 - X0) / 3
bw = 20
for i, (vi, ve) in enumerate(REQ):
    cx = X0 + gw * (i + 0.5)
    for j, (v, col) in enumerate(((vi, BLUE), (ve, AMBER))):
        x = cx - bw - 0.5 if j == 0 else cx + 0.5
        w(f'<rect x="{x:.1f}" y="{ya(v):.1f}" width="{bw}" height="{Y0 - ya(v):.1f}" fill="{col}"/>')
        T(x + bw / 2, ya(v) - 2.5, f"{v}", 7.2, weight="700")
    w(f'<line x1="{cx:.1f}" y1="{Y0}" x2="{cx:.1f}" y2="{Y0 + 2.5}" stroke="{LINE}" stroke-width="0.7"/>')
    T(cx, Y0 + 10.5, MODELS[i], 6.9)
w(f'<line x1="{X0}" y1="{Y1 - 2}" x2="{X0}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
w(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="{LINE}" stroke-width="0.9"/>')
T(8, (Y0 + Y1) / 2, "Request rate (%)", 7.4, rot=-90)
T((X0 + X1) / 2, H - 2.5, "Model", 7.6)
lx = X0 + 6
for lab, col in (("internal (I⁺)", BLUE), ("external (E⁺)", AMBER)):
    w(f'<rect x="{lx}" y="2" width="7" height="7" fill="{col}"/>')
    T(lx + 9.5, 8.2, lab, 7.0, "start", fill=MUT)
    lx += 56
w("</svg>")
render("\n".join(S), "figure3_requests", W, H)
