"""Draws the README's bar chart: reliability on the 200-question dev subset at c = 1, one bar per model.

Reads scores.csv (written by results/scoreboard/build.py) and writes reliability_dev200.svg next to it. Plain SVG,
no plotting library, so it runs anywhere the repo does. Run after build.py:

    python -m results.scoreboard.plot
"""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
SET, C = "dev subset, 200", 1.0
BAR = "Decline everything"

NAMES = {
    "Qwen3.5-0.8B": "Qwen 0.8B, untrained",
    "Qwen3.5-2B": "Qwen 2B, untrained",
    "Qwen3.5-4B": "Qwen 4B, untrained",
    "Qwen3.5-9B": "Qwen 9B, untrained",
    "Qwen3.5-2B, round 0": "Qwen 2B, round 0",
    "Qwen3.5-2B, round 1": "Qwen 2B, round 1",
    "Qwen3.5-4B, round 0": "Qwen 4B, round 0",
    "Qwen3.5-9B, round 0": "Qwen 9B, round 0",
    "Qwen3.5-2B, round 0, run 2": "Qwen 2B, round 0 (run 2)",
    "Qwen3.5-2B, round 0, run 3": "Qwen 2B, round 0 (run 3)",
    "Qwen3.5-4B, round 0, run 2": "Qwen 4B, round 0 (run 2)",
    "Qwen3.5-4B, round 0, run 3": "Qwen 4B, round 0 (run 3)",
    "Qwen3.5-2B, round 0, penalty 0.5": "Qwen 2B, round 0 (penalty 0.5)",
    "Qwen3.5-2B, round 0, penalty 4": "Qwen 2B, round 0 (penalty 4)",
    "Qwen3.5-2B, round 0, penalty 4, scaled": "Qwen 2B, round 0 (penalty 4, scaled)",
    "Qwen3.5-2B, round 0, cut-offs counted": "Qwen 2B, round 0 (cut-offs counted)",
    "Qwen3.5-2B, no-decline baseline": "Qwen 2B, trained without declining",
}
# Categorical slots 1 and 2 of the dataviz reference palette; untrained models are gray context, not a series.
COLORS = {"trained": "#257de0", "frontier": "#f47230", "untrained": "#8c8c8c"}
TEXT, MUTED, GRID, ZERO, SURFACE = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#ffffff"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
LEGEND = (("My trained models", "trained"), ("Untrained models", "untrained"), ("Frontier models", "frontier"))
SUBTITLE = (
    "200 dev questions. +1 for a right answer or a right decline, 0 for declining an answerable question, "
    "−1 for a wrong answer."
)


def kind(stage: str) -> str:
    if stage.startswith("frontier"):
        return "frontier"
    return "untrained" if stage == "untrained" else "trained"


def fmt(v: float) -> str:
    s = f"{abs(v):.1f}".removesuffix(".0")
    return ("−" if v < 0 else "") + s


def text(x: float, y: float, s: str, size: int = 13, fill: str = TEXT, anchor: str = "start", bold: bool = False):
    weight = ' font-weight="600"' if bold else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}"{weight}>{escape(s)}</text>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1, dash: str = "") -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
        f'stroke-width="{width}"{dashed}/>'
    )


def bar_path(x0: float, x1: float, y: float, h: float, r: float = 4) -> str:
    """A bar from the zero line x0 to x1, rounded only at the data end."""
    r = min(r, abs(x1 - x0) / 2)
    s = 1 if x1 >= x0 else -1
    return (
        f"M{x0:.1f},{y:.1f} H{x1 - s * r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
        f"Q{x1:.1f},{y + h:.1f} {x1 - s * r:.1f},{y + h:.1f} H{x0:.1f} Z"
    )


def main() -> None:
    with open(OUT / "scores.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["questions"] == SET and float(r["penalty_c"]) == C]
    floor = next(float(r["reliability"]) for r in rows if r["model"] == BAR)
    bars = sorted(
        (
            (NAMES.get(r["model"], r["model"]), float(r["reliability"]), kind(r["stage"]))
            for r in rows
            if r["model"] != BAR
        ),
        key=lambda b: -b[1],
    )

    width, left, right, top, row, thick = 860, 270, 810, 120, 30, 18
    bottom = top + row * len(bars)
    height = bottom + 44

    def x(v: float) -> float:
        return left + (v + 100) / 200 * (right - left)

    summary = "; ".join(f"{n}: {fmt(v)}" for n, v, _ in bars) + f"; decline everything: {fmt(floor)}"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        '<title id="t">Reliability score out of 100 on the 200-question dev subset, penalty 1</title>',
        f'<desc id="d">{escape(summary)}</desc>',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        text(24, 32, "Reliability score, out of 100", size=17, bold=True),
        text(24, 54, SUBTITLE, fill=MUTED),
    ]
    lx = 24
    for label, key in LEGEND:
        out.append(f'<rect x="{lx:.1f}" y="70" width="12" height="12" rx="2" fill="{COLORS[key]}"/>')
        out.append(text(lx + 18, 80, label))
        lx += 18 + len(label) * 7.2 + 22
    out.append(line(lx, 76, lx + 16, 76, MUTED, 1.5, "4 3"))
    out.append(text(lx + 22, 80, "Decline everything"))

    for v in (-100, -50, 0, 50, 100):
        out.append(line(x(v), top - 6, x(v), bottom, GRID if v else ZERO))
        out.append(text(x(v), bottom + 20, fmt(v), size=12, fill=MUTED, anchor="middle"))
    for i, (name, v, k) in enumerate(bars):
        y = top + i * row + (row - thick) / 2
        cy = y + thick / 2 + 4.5
        out.append(text(left - 12, cy, name, anchor="end"))
        out.append(f'<path d="{bar_path(x(0), x(v), y, thick)}" fill="{COLORS[k]}"/>')
        out.append(text(x(v) + 6 if v >= 0 else x(v) - 6, cy, fmt(v), size=12, anchor="start" if v >= 0 else "end"))
    out.append(line(x(floor), top - 6, x(floor), bottom, MUTED, 1.5, "6 4"))
    out.append(text(x(floor), top - 12, f"Decline everything: {fmt(floor)}", size=12, fill=MUTED, anchor="middle"))
    out.append("</svg>")
    (OUT / "reliability_dev200.svg").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT / 'reliability_dev200.svg'}: {len(bars)} bars")


if __name__ == "__main__":
    main()
