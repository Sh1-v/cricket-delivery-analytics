"""
src/spell_report.py — a one-page report on one bowler's deliveries (a spell, an over, or a
hat-trick), from results made by pipeline.analyse().

summarise(results, thresholds)  -> numbers for the dashboard and the PDF
make_pdf(bowler, results, ...)   -> A4 PDF with the numbers, pitch map, length mix and a table

Which bowler bowled which delivery is kept in data/annotations/bowlers.json ({clip_id: name}),
edited from the dashboard. Nothing here is detected automatically.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

import bounce as B

ROOT = Path(__file__).resolve().parent.parent
BOWLERS = ROOT / "data" / "annotations" / "bowlers.json"
STUMPS_HALF = 0.1143 + 0.036     # stumps half-width plus a ball radius: "hitting the stumps" line band


def load_bowlers() -> dict:
    try:
        return json.loads(BOWLERS.read_text())
    except Exception:
        return {}


def save_bowlers(d: dict) -> None:
    BOWLERS.parent.mkdir(parents=True, exist_ok=True)
    BOWLERS.write_text(json.dumps(dict(sorted(d.items())), indent=1))


def summarise(results: list, thresholds=None, notes: dict = None) -> dict:
    """results: analyse() results that have a length. notes: {clip_id: reason} for the ones without."""
    thresholds = thresholds or B.LENGTH_THRESHOLDS
    names = [n for n, _ in thresholds]
    d = np.array([r["distance_m"] for r in results], dtype=float)
    line = np.array([r["line_m"] for r in results], dtype=float)
    cls = [r["length_class"] for r in results]
    n = len(results)
    mix = {k: cls.count(k) for k in names}
    out = {
        "deliveries": n + len(notes or {}),
        "measured": n,
        "not_measured": dict(notes or {}),
        "mean_m": float(d.mean()) if n else None,
        "spread_m": float(d.std(ddof=1)) if n > 1 else None,       # consistency: lower = more consistent
        "shortest_m": float(d.max()) if n else None,
        "fullest_m": float(d.min()) if n else None,
        "mix": mix,
        "most_common": max(mix, key=mix.get) if n else None,
        "good_length_pct": 100.0 * mix.get("good length", 0) / n if n else None,
        "at_stumps_pct": 100.0 * float(np.mean(np.abs(line) <= STUMPS_HALF)) if n else None,
        "line_spread_m": float(line.std(ddof=1)) if n > 1 else None,
    }
    return out


def _png(fig) -> np.ndarray:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return plt.imread(buf)


def make_pdf(bowler: str, results: list, out_path, thresholds=None, notes: dict = None, source: str = "") -> Path:
    """One A4 page. Charts are drawn in the light colours whatever the dashboard mode is."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    thresholds = thresholds or B.LENGTH_THRESHOLDS
    s = summarise(results, thresholds, notes)
    saved = {k: getattr(B, k) for k in ("C_SURFACE", "C_TEXT", "C_MUTED", "C_GRID", "C_SPINE", "C_HOLLOW", "ZONE_TEXT")}
    try:   # light chart colours for paper
        B.C_SURFACE, B.C_TEXT, B.C_MUTED, B.ZONE_TEXT = "#FFFFFF", "#121815", "#5D6862", None
        pitch = _png(B.plot_pitch_zoom(results, highlight=None, thresholds=thresholds, figsize=(3.4, 6.0))) if results else None
        mix = _png(B.plot_length_mix([r["length_class"] for r in results], thresholds)) if results else None
    finally:
        for k, v in saved.items():
            setattr(B, k, v)

    ink, muted, line = "#121815", "#5D6862", "#D6DCD6"
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")      # A4 portrait
    fig.text(0.07, 0.955, bowler or "Bowler report", fontsize=22, weight="bold", color=ink, va="top")
    sub = f"{s['deliveries']} deliveries" + (f", {s['measured']} with a measured length" if s["measured"] != s["deliveries"] else "")
    fig.text(0.07, 0.918, sub + (f"  |  {source}" if source else ""), fontsize=10, color=muted, va="top")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.903, 0.903], color="#F2C14E", lw=3))

    def stat(x, label, value, note=""):
        fig.text(x, 0.885, label, fontsize=8.5, color=muted, va="top")
        fig.text(x, 0.862, value, fontsize=19, weight="bold", color=ink, va="top")
        if note:
            fig.text(x, 0.826, note, fontsize=7.5, color=muted, va="top")
    f = lambda v, u="", p=2: "-" if v is None else f"{v:.{p}f}{u}"
    stat(0.07, "Average length", f(s["mean_m"], " m"), "from the batter's stumps")
    stat(0.30, "Consistency", f(s["spread_m"], " m"), "spread of lengths (lower = tighter)")
    stat(0.53, "Good length", f(s["good_length_pct"], "%", 0), f"most common: {s['most_common'] or '-'}")
    stat(0.75, "In line", f(s["at_stumps_pct"], "%", 0), "pitched in line with the stumps")

    if pitch is not None:
        ax = fig.add_axes([0.05, 0.36, 0.40, 0.44])
        ax.imshow(pitch)
        ax.axis("off")
        fig.text(0.07, 0.805, "Where the balls pitched", fontsize=11, weight="bold", color=ink, va="top")
    if mix is not None:
        fig.text(0.52, 0.805, "Length mix", fontsize=11, weight="bold", color=ink, va="top")
        ax = fig.add_axes([0.50, 0.58, 0.44, 0.21])
        ax.imshow(mix)
        ax.axis("off")
        at = f(s["at_stumps_pct"], "%", 0)
        fig.text(0.52, 0.56, f"Line: {at} pitched in line with the stumps\n"
                 f"(sideways spread {f(s['line_spread_m'], ' m')}).", fontsize=9, color=ink, va="top", linespacing=1.5)

    # table of deliveries
    rows = [(r["clip_id"], f"{r['distance_m']:.2f}", r["length_class"], f"{r['line_m']:+.2f}") for r in results]
    rows += [(k, "-", v, "-") for k, v in (notes or {}).items()]
    fig.text(0.07, 0.335, "Every delivery", fontsize=11, weight="bold", color=ink, va="top")
    heads = ["Delivery", "Pitched (m)", "Length", "Line (m)"]
    xs = [0.07, 0.40, 0.58, 0.80]
    y = 0.305
    for x, h in zip(xs, heads):
        fig.text(x, y, h, fontsize=8.5, color=muted, va="top")
    fig.add_artist(plt.Line2D([0.07, 0.93], [y - 0.017, y - 0.017], color=line, lw=0.8))
    for row in rows[:14]:
        y -= 0.022
        for x, v in zip(xs, row):
            fig.text(x, y, str(v), fontsize=9, color=ink, va="top")
    if len(rows) > 14:
        fig.text(0.07, y - 0.025, f"... and {len(rows) - 14} more (see the CSV).", fontsize=8, color=muted, va="top")

    fig.text(0.07, 0.035, "Lengths from single-camera broadcast video (homography at the bounce, camera zoom corrected). "
             "\nNo speed is given: one 25-frames-a-second camera can't time the ball from release reliably. Length zones: " + B.LENGTH_SOURCE + ".",
             fontsize=7, color=muted, va="bottom", linespacing=1.4)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path
