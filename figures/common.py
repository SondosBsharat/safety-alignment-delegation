"""Shared helpers for the paper figures: write an SVG, then render PDF + PNG with headless Chrome.

No extra Python packages are needed (only the standard library and Google Chrome).
Chrome-written files get the macOS quarantine flag, so the PDF is printed to a temp dir and its bytes copied.
"""
import subprocess
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

# Colours shared by all figures (same as Figure 1).
INK, MUT, LINE, GRID = "#1f2328", "#5c6570", "#3a414a", "#d0d4d9"
BLUE, BLUE_BG = "#1D4F91", "#EAF1FA"      # internal / preserved
AMBER, AMBER_BG = "#B4690E", "#FDF3E4"    # external
RED, GREEN = "#B23A3A", "#2E7D4F"
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"


def render(svg: str, name: str, W: float, H: float) -> None:
    """Save <name>.svg, <name>.pdf (vector, for LaTeX) and <name>.png (3x preview) in ./output."""
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.svg").write_text(svg)
    page = (f'<!doctype html><html><head><meta charset=utf-8><style>@page {{ size: {W / 96}in {H / 96}in; margin:0 }}'
            f' html,body {{ margin:0; background:#fff }} svg {{ display:block }}</style></head><body>{svg}</body></html>')
    tmpdir = Path(tempfile.mkdtemp())
    html = tmpdir / "page.html"
    html.write_text(page)
    pdf, png = tmpdir / "fig.pdf", tmpdir / "fig.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--force-device-scale-factor=3",
                    f"--window-size={int(W)},{int(H)}", f"--screenshot={png}", html.as_uri()],
                   check=True, capture_output=True, timeout=120)
    (OUT / f"{name}.pdf").write_bytes(pdf.read_bytes())
    (OUT / f"{name}.png").write_bytes(png.read_bytes())
    print("wrote", OUT / f"{name}.pdf")
