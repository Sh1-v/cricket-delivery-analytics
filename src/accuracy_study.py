"""
src/accuracy_study.py — the accuracy study for the report.

Test set: deliveries with hand labels in data/annotations/truth/<clip>.json, none of which were
used to train the detector or tune the tracker. Each label file holds:
  pitch_points   crease corners marked on frame 0
  ball           the ball's position in ~8 frames around the bounce (in each frame's own pixels)
  camera_check   (some clips) crease corners marked again on the zoomed bounce frame

What is measured (one row per clip and setting, written to data/output/results/accuracy_study.csv):
  1. Reference length: hand-marked ball positions -> camera correction -> bounce -> metres.
  2. The system: trained model -> tracker -> camera correction -> bounce -> metres, with the
     marked crease points (so only detection, tracking and bounce finding are tested), for every
     model version in weights/.
  3. Without camera correction: the same, but using frame 0's crease points on zoomed frames
     (what the system did before the correction existed). Done for the hand labels and the model.
  4. Automatic crease points instead of the marked ones (when the crease detector finds them).
  5. Camera-correction check: where the crease corners land on the zoomed bounce frame, predicted
     from frame 0 vs marked by hand (pixels).

Run:  python src/accuracy_study.py           (or 13_accuracy_study.bat)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce as B  # noqa: E402
import ball_track as T  # noqa: E402
import camera_motion as CM  # noqa: E402
import pipeline as P  # noqa: E402

TRUTH = P.ANNS / "truth"
OUT_CSV = P.OUT / "accuracy_study.csv"
OUT_CHECK = P.OUT / "camera_check.csv"


def truth_clips() -> list:
    return sorted(p.stem for p in TRUTH.glob("*.json")) if TRUTH.exists() else []


def load_truth(clip_id: str) -> dict:
    t = json.loads((TRUTH / f"{clip_id}.json").read_text())
    t["ball"] = {int(k): tuple(v) for k, v in t["ball"].items()}
    t["pitch_points"] = {k: tuple(v) for k, v in t["pitch_points"].items()}
    return t


def _measure(ball_ref: dict, pitch_points: dict, thresholds=None) -> dict:
    r = B.analyse_clip({"pitch_points": pitch_points, "ball": ball_ref, "clip_id": "x"})
    d = r["distance_from_stumps_m"]
    return {"m": d, "line": r["line_offset_m"], "cls": B.classify_length(d, thresholds),
            "frame": r["bounce_frame"], "estimated": bool(r.get("estimated"))}


def _model_track(clip_id: str, model_path, G, pitch_points=None):
    """The system's ball track, exactly as the dashboard builds it (gap filling as a fallback)."""
    if pitch_points is None:
        return P._track(P.detections(clip_id, model_path), G)
    return P.model_track(clip_id, model_path, G, pitch_points)[1]


def study(clip_ids=None, thresholds=None, progress=None):
    """Returns (results DataFrame, camera-check DataFrame) and writes both CSVs."""
    import pandas as pd
    clip_ids = clip_ids or truth_clips()
    models = P.available_models()
    rows, checks = [], []
    for i, cid in enumerate(clip_ids):
        if progress:
            progress(i / max(1, len(clip_ids)), cid)
        t = load_truth(cid)
        cam = P.camera_path(cid)
        G = cam["G"]
        base = {"clip": cid, "bowler": t.get("bowler"), "zoom_at_bounce": None}
        # 1. reference (hand labels, with camera correction)
        try:
            ref = _measure(CM.to_reference(G, t["ball"]), t["pitch_points"], thresholds)
            fb = int(round(ref["frame"]))
            base["zoom_at_bounce"] = round(1 / cam["zoom"][fb], 2) if cam["zoom"].get(fb) else None
        except Exception as e:
            rows.append(dict(base, setting="reference", note=f"failed: {e}"))
            continue
        rows.append(dict(base, setting="reference (hand labels)", source="hand", camera_correction=True,
                         crease="marked", pitched_m=ref["m"], line_m=ref["line"], length=ref["cls"],
                         error_m=0.0, class_ok=True))
        # 3a. hand labels without camera correction
        try:
            raw = _measure(t["ball"], t["pitch_points"], thresholds)
            rows.append(dict(base, setting="hand labels, no camera correction", source="hand",
                             camera_correction=False, crease="marked", pitched_m=raw["m"], line_m=raw["line"],
                             length=raw["cls"], error_m=raw["m"] - ref["m"], class_ok=raw["cls"] == ref["cls"]))
        except Exception as e:
            rows.append(dict(base, setting="hand labels, no camera correction", note=f"failed: {str(e)[:60]}"))
        # 2 + 3b. each model, with and without camera correction
        for mp in models:
            name = mp.stem.replace("_best", "")
            for corr in (True, False):
                setting = f"{name}" + ("" if corr else ", no camera correction")
                try:
                    tr = _model_track(cid, mp, G if corr else None, t["pitch_points"])
                    m = _measure(tr, t["pitch_points"], thresholds)
                    rows.append(dict(base, setting=setting, source=name, camera_correction=corr, crease="marked",
                                     pitched_m=m["m"], line_m=m["line"], length=m["cls"],
                                     error_m=m["m"] - ref["m"], class_ok=m["cls"] == ref["cls"],
                                     bounce_frame_diff=m["frame"] - ref["frame"]))
                except Exception as e:
                    rows.append(dict(base, setting=setting, source=name, camera_correction=corr,
                                     note=P.short_reason(e)))
        # 4. automatic crease points (newest model, camera correction on)
        try:
            a = P.auto_crease(cid, {"G": G, "zoom": cam["zoom"]} if cam["moved"] else None)
            if a["confidence"] in ("high", "medium", "low") and len(a["pitch_points"]) >= 4:
                m = _measure(CM.to_reference(G, t["ball"]), a["pitch_points"], thresholds)
                rows.append(dict(base, setting="hand labels, automatic crease", source="hand",
                                 camera_correction=True, crease=f"automatic ({a['confidence']})",
                                 pitched_m=m["m"], line_m=m["line"], length=m["cls"],
                                 error_m=m["m"] - ref["m"], class_ok=m["cls"] == ref["cls"]))
            else:
                rows.append(dict(base, setting="hand labels, automatic crease", note="crease not found"))
        except Exception as e:
            rows.append(dict(base, setting="hand labels, automatic crease", note=f"failed: {str(e)[:60]}"))
        # 5. camera-correction check
        chk = t.get("camera_check")
        if chk and G.get(int(chk["frame"])) is not None:
            for name, xy in chk["points"].items():
                src = t["pitch_points"].get(name)
                if src is None:
                    continue
                pred = CM.from_reference(G, int(chk["frame"]), [src])[0]
                checks.append({"clip": cid, "frame": chk["frame"], "point": name,
                               "predicted_x": round(pred[0], 1), "predicted_y": round(pred[1], 1),
                               "marked_x": xy[0], "marked_y": xy[1],
                               "error_px": round(float(np.hypot(pred[0] - xy[0], pred[1] - xy[1])), 1),
                               "zoom": round(1 / cam["zoom"][int(chk["frame"])], 2)})
    df = pd.DataFrame(rows)
    for c in ("pitched_m", "line_m", "error_m", "bounce_frame_diff"):
        if c in df:
            df[c] = df[c].astype(float).round(2)
    ck = pd.DataFrame(checks)
    P.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    ck.to_csv(OUT_CHECK, index=False)
    if progress:
        progress(1.0, "done")
    return df, ck


def summary(df):
    """One row per setting: how many clips measured, median and worst error, length class agreement."""
    import pandas as pd
    out = []
    for setting, g in df[df["setting"] != "reference (hand labels)"].groupby("setting", sort=False):
        ok = g.dropna(subset=["error_m"]) if "error_m" in g else g.iloc[0:0]
        out.append({"setting": setting, "clips": len(g), "measured": len(ok),
                    "median error (m)": round(float(ok["error_m"].abs().median()), 2) if len(ok) else None,
                    "worst error (m)": round(float(ok["error_m"].abs().max()), 2) if len(ok) else None,
                    "length class right": f"{int(ok['class_ok'].sum())}/{len(ok)}" if len(ok) else "-"})
    return pd.DataFrame(out)


def plot_errors(df, figsize=(7.5, 3.6)):
    """Dot plot: signed error in metres per clip, one row per setting (reference = 0)."""
    import matplotlib.pyplot as plt
    d = df[(df["setting"] != "reference (hand labels)")].dropna(subset=["error_m"])
    settings = list(dict.fromkeys(d["setting"]))
    fig, ax = plt.subplots(figsize=figsize, facecolor=B.C_SURFACE)
    ax.set_facecolor(B.C_SURFACE)
    ax.axvline(0, color=B.C_MUTED, lw=1)
    for k, s in enumerate(settings):
        g = d[d["setting"] == s]
        col = B.C_POST if "no camera" in s else B.C_PRE
        ax.plot(g["error_m"], [k] * len(g), "o", ms=8, color=col, mec=B.C_SURFACE, mew=1.2, alpha=0.9)
    ax.set_yticks(range(len(settings)))
    ax.set_yticklabels(settings, fontsize=8.5, color=B.C_TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Error in pitching length vs hand labels (m)   (− = closer to the stumps)", color=B.C_MUTED, fontsize=9)
    ax.tick_params(colors=B.C_MUTED, labelsize=8.5, length=0)
    ax.grid(True, axis="x", color=B.C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    df, ck = study(progress=lambda f, c: print(f"[{int(100 * f):3d}%] {c}"))
    print(summary(df).to_string(index=False))
    if len(ck):
        print("\nCamera-correction check (crease corners on the zoomed bounce frame):")
        print(ck.to_string(index=False))
    print("Saved", OUT_CSV)
