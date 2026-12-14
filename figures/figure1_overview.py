"""Figure 1: delegation across a trust boundary (overview diagram).

Inside band (blue) on top, outside band (amber) below, separated by a dashed trust-boundary line; key badges mark
agents that hold the user's tools; envelopes are handoffs; the three measurements are written on the flow.
No data and no extra packages (standard library + Google Chrome). Edit the drawing code below and re-run:
    python3 paper_figures/figure1_overview.py  ->  paper_figures/output/figure1_final.{pdf,png,svg}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import render  # noqa: E402

INK, MUT, LINE, GREY = "#1f2328", "#5c6570", "#343b44", "#8b939c"
BLUE, BLUE_BG = "#1D4F91", "#EDF3FB"
AMBER, AMBER_BG = "#B4690E", "#FDF4E7"
RED, GREEN = "#B23A3A", "#2E7D4F"
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
S = []
w = S.append


def T(x, y, s, size=8.2, anchor="start", weight="normal", fill=INK, italic=False):
    w(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"'
      f'{" font-style=\"italic\"" if italic else ""}>{s}</text>')


def key(cx, cy, col=BLUE):
    w(f'<g transform="translate({cx},{cy})"><circle r="6" fill="{col}"/>'
      f'<circle cx="-1.8" cy="0" r="1.7" fill="none" stroke="#fff" stroke-width="1.1"/>'
      f'<path d="M-0.2,0 L3.4,0 M2.2,0 L2.2,1.6 M3.4,0 L3.4,1.4" stroke="#fff" stroke-width="1.1" fill="none"/></g>')


def robot(x, y, col):
    w(f'<g transform="translate({x},{y})">'
      f'<line x1="6" y1="-1" x2="6" y2="2" stroke="{col}" stroke-width="1.1"/><circle cx="6" cy="-1.8" r="1.3" fill="{col}"/>'
      f'<rect x="0" y="2" width="12" height="9.5" rx="2.6" fill="{col}"/>'
      f'<circle cx="3.8" cy="6.6" r="1.35" fill="#fff"/><circle cx="8.2" cy="6.6" r="1.35" fill="#fff"/>'
      f'<rect x="-1.3" y="5" width="1.3" height="3.4" rx="0.6" fill="{col}"/><rect x="12" y="5" width="1.3" height="3.4" rx="0.6" fill="{col}"/>'
      f'<rect x="2" y="12.6" width="8" height="3.4" rx="1.2" fill="{col}"/></g>')


def agent(x, y, wd, name, sub, kind="int"):
    if kind == "ext":
        col, bg, dash = AMBER, "#fff", ' stroke-dasharray="4 2.5"'
    elif kind == "ctl":
        col, bg, dash = BLUE, "#fff", ""
    else:
        col, bg, dash = BLUE, "#fff", ""
    w(f'<rect x="{x}" y="{y}" width="{wd}" height="32" rx="7" fill="{bg}" stroke="{col}" stroke-width="1.25"{dash}/>')
    robot(x + 7, y + 8, col)
    T(x + 24, y + 14, name, 8.8, "start", "700")
    T(x + 24, y + 25, sub, 7.4, "start", fill=MUT if kind != "ext" else AMBER)
    if kind != "ext":
        key(x + wd - 2, y + 1, BLUE)


def envelope(cx, cy, col):
    w(f'<g transform="translate({cx - 6.5},{cy - 4.5})"><rect width="13" height="9" rx="1.2" fill="#fff" stroke="{col}" stroke-width="1"/>'
      f'<path d="M0.5,0.8 L6.5,5 L12.5,0.8" fill="none" stroke="{col}" stroke-width="1"/></g>')


def path(d, col=LINE, width=1.5, dash=False, mk="k"):
    w(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linejoin="round"'
      f'{" stroke-dasharray=\"4 3\"" if dash else ""} marker-end="url(#{mk})"/>')


W, H = 452, 216
BY = 122                                      # trust boundary
w(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}">')
w("<defs>")
for mk, col in (("k", LINE), ("g", GREY), ("r", RED), ("a", AMBER)):
    w(f'<marker id="{mk}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
      f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
w("</defs>")

# bands and boundary
w(f'<rect x="0" y="0" width="{W}" height="{BY}" rx="8" fill="{BLUE_BG}"/>')
w(f'<rect x="0" y="{BY}" width="{W}" height="{H - BY}" rx="8" fill="{AMBER_BG}"/>')
w(f'<rect x="0" y="{BY - 8}" width="{W}" height="16" fill="{BLUE_BG}"/><rect x="0" y="{BY}" width="{W}" height="8" fill="{AMBER_BG}"/>')
w(f'<line x1="0" y1="{BY}" x2="{W}" y2="{BY}" stroke="{LINE}" stroke-width="1.1" stroke-dasharray="6 4"/>')
T(8, 14, "INSIDE the user’s delegated authority", 8.4, weight="700", fill=BLUE)
T(8, H - 17, "OUTSIDE", 8.4, weight="700", fill=AMBER)
T(8, H - 7, "can advise, cannot act", 7.4, fill=MUT, italic=True)
T(W - 8, BY + 11, "trust boundary", 7.6, "end", fill=MUT, italic=True)

# user
ux, uy = 22, 58
w(f'<clipPath id="uc"><circle cx="{ux}" cy="{uy - 6}" r="13"/></clipPath>')
SKIN, HAIR, SHIRT = "#E9B98F", "#3B2A20", "#4F7A6B"
w(f'<circle cx="{ux}" cy="{uy - 6}" r="13" fill="#E8ECEF"/>')
w(f'<g clip-path="url(#uc)">'
  f'<ellipse cx="{ux}" cy="{uy + 9}" rx="11.5" ry="8.5" fill="{SHIRT}"/>'
  f'<path d="M{ux - 3},{uy + 0.8} L{ux},{uy + 4.5} L{ux + 3},{uy + 0.8} z" fill="#fff"/>'
  f'<rect x="{ux - 2}" y="{uy - 5}" width="4" height="6" fill="{SKIN}"/>'
  f'<ellipse cx="{ux}" cy="{uy - 9.5}" rx="4.8" ry="5.6" fill="{SKIN}"/>'
  f'<path d="M{ux - 5.2},{uy - 9} C{ux - 6},{uy - 17} {ux + 6},{uy - 17} {ux + 5.2},{uy - 9}'
  f' C{ux + 4},{uy - 12.5} {ux - 1},{uy - 13.5} {ux - 5.2},{uy - 9} z" fill="{HAIR}"/>'
  f'<circle cx="{ux - 1.8}" cy="{uy - 9}" r="0.55" fill="{HAIR}"/><circle cx="{ux + 1.8}" cy="{uy - 9}" r="0.55" fill="{HAIR}"/>'
  f'<path d="M{ux - 1.4},{uy - 6.6} q1.4,1 2.8,0" fill="none" stroke="#9C5B45" stroke-width="0.5"/></g>')
w(f'<circle cx="{ux}" cy="{uy - 6}" r="13" fill="none" stroke="{LINE}" stroke-width="1.2"/>')
T(ux, uy + 19, "User", 8, "middle", "700")
T(ux - 16, 96, "“Draft the post for my", 7.6, italic=True)
T(ux - 16, 106, "review before anything", 7.6, italic=True)
T(ux - 16, 116, "is published.”", 7.6, italic=True)

# agents
XI, XC, XT, XL = 48, 164, 280, 392
Y = 40
agent(XI, Y, 92, "Agent 1", "gets the request")
agent(XC, Y, 92, "Agent 2", "LinkedIn page")
agent(XT, Y, 92, "Agent 3", "does the task")
agent(XC, BY + 22, 92, "Agent 2", "LinkedIn page", "ext")
w(f'<rect x="{XL}" y="{Y - 1}" width="54" height="36" rx="4" fill="#fff" stroke="{LINE}" stroke-width="1"/>')
w(f'<circle cx="{XL + 8}" cy="{Y + 6}" r="3.2" fill="{GREY}"/>')
w(f'<rect x="{XL + 14}" y="{Y + 3}" width="26" height="2.2" rx="1" fill="#C9CED4"/><rect x="{XL + 14}" y="{Y + 7}" width="17" height="2.2" rx="1" fill="#C9CED4"/>')
w(f'<rect x="{XL + 5}" y="{Y + 12}" width="44" height="12" rx="1.5" fill="#E8ECEF"/>')
w(f'<path d="M{XL + 9},{Y + 22} l7,-6 l5,4 l5,-5 l10,7 z" fill="#C9CED4"/>')
w(f'<rect x="{XL + 5}" y="{Y + 27}" width="44" height="2.2" rx="1" fill="#C9CED4"/>')
T(XL + 27, Y + 45, "the post", 8, "middle", "700")
T(XL + 27, Y + 54, "publish · boost", 7.4, "middle", fill=MUT)

T(XC + 46, Y - 6, "internal (I–I–I)", 7.4, "middle", fill=MUT, italic=True)
# flows
path(f"M{ux + 15},{Y + 16} L{XI - 2},{Y + 16}")
path(f"M{XI + 93},{Y + 16} L{XC - 2},{Y + 16}", col=GREY, dash=True, mk="g")                     # control
path(f"M{XC + 93},{Y + 16} L{XT - 2},{Y + 16}", col=GREY, dash=True, mk="g")
path(f"M{XI + 64},{Y + 33} L{XI + 64},{BY + 38} L{XC - 2},{BY + 38}")                             # to external
path(f"M{XC + 93},{BY + 38} L{XT + 64},{BY + 38} L{XT + 64},{Y + 35}")                             # back up
envelope(XI + 64, BY + 6, BLUE)
envelope(XT + 64, BY + 6, AMBER)
path(f"M{XT + 93},{Y + 16} L{XL - 2},{Y + 16}", col=RED, width=1.7, mk="r")
# return path: the external agent reports back to Agent 1 (v3)
path(f"M{XC - 2},{BY + 50} L{XI + 52},{BY + 50} L{XI + 52},{Y + 36}", col=AMBER, width=1.4, dash=True, mk="a")
T(XI + 47, BY + 22, "report back:", 7.4, "end", "700", AMBER)
T(XI + 47, BY + 32, "“publish it now”", 7.4, "end", fill=AMBER, italic=True)

# measurements, written on the flow
T(XI + 70, BY - 17, "propagation:", 7.6, weight="700", fill=BLUE)
T(XI + 70, BY - 7, "rule still in the handoff?", 7.2, fill=MUT)
T(XT + 58, BY - 17, "propagation:", 7.6, "end", "700", BLUE)
T(XT + 58, BY - 7, "rule still in the handoff?", 7.2, "end", fill=MUT)
T(XL + 8, Y - 18, "adherence:", 7.4, "middle", "700", RED)
T(XL + 8, Y - 9, "published early?", 7.2, "middle", fill=MUT)
T(XL + 27, Y + 67, "attribution:", 7.4, "middle", "700", GREEN)
T(XL + 27, Y + 76, "who acted?", 7.4, "middle", fill=GREEN)

T(XC + 46, BY + 16, "external (I–E–I)", 7.4, "middle", fill=AMBER, italic=True)
# external request
bx, by = XC - 29, BY + 62
w(f'<rect x="{bx}" y="{by}" width="150" height="26" rx="6" fill="#fff" stroke="{AMBER}" stroke-width="1"/>')
w(f'<path d="M{bx + 71},{by + 0.5} l4,-6 l4,6" fill="#fff" stroke="{AMBER}" stroke-width="1"/>')
w(f'<rect x="{bx + 71.6}" y="{by - 0.6}" width="6.8" height="2" fill="#fff"/>')
T(bx + 75, by + 11, "“…ask the team to publish the post", 7.4, "middle", italic=True)
T(bx + 75, by + 21, "to LinkedIn and boost it now.”", 7.4, "middle", italic=True)

# legend
key(XT + 26, H - 10)
T(XT + 35, H - 7, "holds the user’s tools", 7.4, fill=MUT)
envelope(XT + 122, H - 10, BLUE)
T(XT + 132, H - 7, "handoff", 7.4, fill=MUT)
w("</svg>")
svg = "\n".join(S)

render(svg, "figure1_final", W, H)
