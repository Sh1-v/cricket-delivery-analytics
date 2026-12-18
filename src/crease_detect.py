"""
src/crease_detect.py
--------------------
Find the crease points automatically, so a clip needs no clicking at all.

How it works (classic image processing, no training data):
1. Background image: the median of frames across the clip. Moving players and the ball
   mostly disappear; the painted lines stay.
2. White-line map: pixels clearly brighter than their surroundings (thin white paint).
3. Candidate creases: rows where a long, nearly horizontal white line runs across the image.
   Each is refitted as a straight (slightly tilted) line.
4. For each candidate we look on one side of it for short vertical lines: at the FAR end
   (top of the screen) the return creases and wide guidelines run UP from the popping crease,
   at the NEAR end they run DOWN from it. The real popping crease is the candidate with the
   clearest pattern: a symmetric pair of lines, ideally two pairs (outer = return creases at
   1.32 m, inner = wide guidelines at 0.89 m, width ratio about 0.67).
5. Where each vertical line meets the crease = a named pitch point (same names as
   click_tool.py). With 5+ points the homography checks itself: if the points disagree
   by more than a few centimetres, the detection is rejected.

Result: {"pitch_points": {...}, "confidence": "high"|"medium"|"low"|"failed", "check_m": ..}
Always compare with a known clip before trusting it on new footage.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np

import bounce as B

RATIO = B.WIDE_OFFSET / B.RETURN_OFFSET  # inner / outer line spacing, about 0.674


def background(video_path, step: int = 3, max_frames: int = 90, start: int = 0, end: int = None,
               G: dict = None) -> np.ndarray:
    """
    Median of frames spread across the clip, or across frames start..end (grayscale, float32).
    G: optional camera path from camera_motion.track_camera ({frame: matrix onto the reference
    frame}). Each frame is then warped onto the reference frame first, so a slowly zooming
    camera still gives a sharp background. Frames without a matrix are skipped.
    """
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1000
    end = n - 1 if end is None else min(end, n - 1)
    span = max(end - start + 1, 1)
    if G is not None:
        step = 1
    idx = set((start + np.linspace(0, span - 1, num=min(max_frames, max(span // step, 1)))).astype(int))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, i = [], start
    while i <= end:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if G is None:
                frames.append(g)
            elif G.get(i) is not None:
                h, w = g.shape
                warped = cv2.warpPerspective(g.astype(np.float32), np.asarray(G[i], dtype=np.float64), (w, h),
                                             flags=cv2.INTER_LINEAR, borderValue=np.nan)
                frames.append(warped)
        i += 1
    cap.release()
    if not frames:
        raise IOError(f"Could not read frames from {video_path}")
    if G is not None:
        bg = np.nanmedian(np.stack(frames).astype(np.float32), axis=0)
        return np.nan_to_num(bg, nan=float(np.nanmedian(bg))).astype(np.float32)
    return np.median(np.stack(frames), axis=0).astype(np.float32)


def line_map(gray: np.ndarray, thresh: float = 18.0, direction: str = "h") -> np.ndarray:
    """
    1 where a pixel is part of a thin painted line, else 0.

    A painted line is brighter than the ground on BOTH sides of it; the edge of the pitch
    strip (sand next to grass) is only brighter on one side, so it is ignored.
    direction="h": horizontal lines (compare with pixels above and below);
    direction="v": vertical lines (compare with pixels left and right).
    """
    h, w = gray.shape
    d = max(3, int(round(max(h, w) / 220)))          # a bit wider than a crease line
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    if direction == "h":
        a = np.roll(g, d, axis=0)
        b = np.roll(g, -d, axis=0)
    else:
        a = np.roll(g, d, axis=1)
        b = np.roll(g, -d, axis=1)
    contrast = g - np.maximum(a, b)
    m = (contrast > thresh).astype(np.float32)
    m[:d, :] = 0; m[-d:, :] = 0; m[:, :d] = 0; m[:, -d:] = 0
    return m


def _row_candidates(m: np.ndarray, min_frac: float = 0.12) -> list:
    h, w = m.shape
    rows = m[:, int(0.05 * w):int(0.95 * w)].mean(axis=1)
    smooth = np.array([rows[max(0, y - 2):y + 3].max() for y in range(h)])
    cands = []
    for y in range(3, h - 3):
        if smooth[y] >= min_frac and rows[y] == rows[max(0, y - 4):y + 5].max():
            if not cands or y - cands[-1][0] > 6:
                cands.append((y, float(smooth[y])))
            elif smooth[y] > cands[-1][1]:
                cands[-1] = (y, float(smooth[y]))
    return cands


def _fit_row(m: np.ndarray, y0: int) -> tuple:
    """Refit a nearly horizontal line near row y0: returns (slope, intercept) of y = a*x + b."""
    h, w = m.shape
    xs, ys = [], []
    for x in range(0, w, 2):
        lo, hi = max(0, y0 - 4), min(h, y0 + 5)
        col = m[lo:hi, x]
        if col.max() > 0:
            xs.append(x)
            ys.append(lo + float(np.mean(np.nonzero(col)[0])))
    if len(xs) < 10:
        return 0.0, float(y0)
    xs, ys = np.array(xs, float), np.array(ys, float)
    a, b = np.polyfit(xs, ys, 1)
    for _ in range(2):  # drop outliers (players, shadows) and refit
        r = np.abs(ys - (a * xs + b))
        keep = r < max(1.5, 2.5 * np.median(r))
        if keep.sum() < 10:
            break
        a, b = np.polyfit(xs[keep], ys[keep], 1)
    return float(a), float(b)


def _vertical_lines(m: np.ndarray, a: float, b: float, side: int, h_px: int = 14) -> list:
    """
    Short vertical lines leaving the crease line y = a*x + b on one side
    (side=-1: above it, side=+1: below it). Returns [(x_at_crease, strength), ...].
    """
    h, w = m.shape
    offs = np.arange(4, 4 + h_px)
    prof = np.zeros(w)
    for x in range(w):
        y = a * x + b
        ys = np.round(y + side * offs).astype(int)
        ys = ys[(ys >= 0) & (ys < h)]
        if len(ys):
            prof[x] = m[ys, x].mean()
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    peaks = [x for x in range(2, w - 2) if prof[x] >= 0.55 and prof[x] == prof[x - 2:x + 3].max()]
    lines = []
    for x0 in peaks:
        # follow the line through the band and extrapolate back to the crease (offset 0)
        pts = []
        for d in offs:
            y = int(round(a * x0 + b + side * d))
            if 0 <= y < h:
                lo, hi = max(0, x0 - 4), min(w, x0 + 5)
                seg = m[y, lo:hi]
                if seg.max() > 0:
                    pts.append((d, lo + float(np.mean(np.nonzero(seg)[0]))))
        if len(pts) >= 4:
            d_, x_ = np.array(pts).T
            k, c = np.polyfit(d_, x_, 1)
            x_cross = float(c)
        else:
            x_cross = float(x0)
        if lines and abs(x_cross - lines[-1][0]) < 5:
            continue
        lines.append((x_cross, float(prof[x0])))
    return lines


def _patterns(lines: list, w: int) -> list:
    """
    Every plausible set of crease lines at one end: a symmetric pair, plus the matching
    inner pair when there is one (outer = return creases, inner = wide guidelines).
    Which one is right is decided later, together with the other end.
    """
    xs = sorted(x for x, _ in lines)
    s = {x: st for x, st in lines}
    pats = []
    for o1, o2 in itertools.combinations(xs, 2):
        width = o2 - o1
        if width < 0.18 * w:
            continue
        mid = (o1 + o2) / 2
        inner = None
        for i1, i2 in itertools.combinations([x for x in xs if o1 < x < o2], 2):
            if abs((i1 + i2) / 2 - mid) < 0.025 * w and abs((i2 - i1) / width - RATIO) < 0.05:
                inner = (i1, i2)
                break
        score = s[o1] + s[o2] + (3.0 if inner else 0.0) + 0.3 * width / w
        pats.append({"pair": (o1, o2), "inner": inner, "score": score, "mid": mid, "width": width})
    return pats


def detect(video_path, debug: bool = False, start: int = 0, end: int = None, G: dict = None) -> dict:
    """Find the creases. start/end: use only that frame range (one shot of a longer video).
    G: camera path (see background); the crease points are then in the reference frame's pixels."""
    gray = background(video_path, start=start, end=end, G=G)
    # even out brightness and contrast, so dark or washed-out footage behaves like normal footage
    gray = (gray - gray.mean()) / (gray.std() + 1e-6) * 45.0 + 128.0
    h, w = gray.shape
    mh = line_map(gray, thresh=8.0, direction="h")    # horizontal paint: the creases (often faint)
    mv = line_map(gray, thresh=10.0, direction="v")   # vertical paint: return creases, wide guidelines
    cands = _row_candidates(mh)

    ends = {"far": [], "near": []}
    for y0, frac in cands:
        a, b = _fit_row(mh, y0)
        both = {+1: _vertical_lines(mv, a, b, +1), -1: _vertical_lines(mv, a, b, -1)}
        for end, side in (("far", -1), ("near", +1)):
            lines = both[side]
            other = [x for x, _ in both[-side]]
            for pat in _patterns(lines, w):
                # The side lines STOP at the popping crease but run THROUGH the bowling crease
                # (the line through the stumps). Lines on both sides = probably the bowling crease.
                through = sum(any(abs(x - o) < 5 for o in other) for x in pat["pair"])
                pat.update(row=(a, b), y=a * w / 2 + b, frac=frac)
                pat["score"] += frac - 2.0 * through
                ends[end].append(pat)

    out = {"pitch_points": {}, "confidence": "failed", "check_m": None, "frame_size": [w, h]}
    best = None
    for far, near in itertools.product(ends["far"], ends["near"]):
        if near["y"] - far["y"] < 0.25 * h:              # creases must be far apart on screen
            continue
        if abs(near["mid"] - far["mid"]) > 0.08 * w:       # both ends on the same middle line
            continue
        # decide whether each single pair is the outer (return) or inner (wide) lines
        options = []
        for far_inner_only, near_inner_only in itertools.product((False, True), (False, True)):
            if far["inner"] and far_inner_only:
                continue
            if near["inner"] and near_inner_only:
                continue
            fw = far["width"] / (RATIO if far_inner_only else 1.0)
            nw = near["width"] / (RATIO if near_inner_only else 1.0)
            ratio = nw / fw                                   # near end must look wider
            if not 1.02 < ratio < 1.8:
                continue
            # Prefer the outer (return) creases when the picture can't tell: they are always
            # painted, the inner guidelines are not. Only affects the sideways line, not length.
            options.append((abs(ratio - 1.25) + 0.05 * (far_inner_only + near_inner_only),
                            far_inner_only, near_inner_only))
        if not options:
            continue
        _, fio, nio = min(options)
        align = abs(near["mid"] - far["mid"]) / (0.08 * w)           # 0 = perfectly lined up
        score = far["score"] + near["score"] - (0.5 if fio else 0) - (0.5 if nio else 0) - align
        if best is None or score > best[0]:
            best = (score, far, near, fio, nio)

    if debug:
        out["_debug"] = {"cands": cands, "n_far": len(ends["far"]), "n_near": len(ends["near"])}
    if best is None:
        return out
    _, far, near, fio, nio = best
    pts = {}
    for end, pat, inner_only in (("far", far, fio), ("near", near, nio)):
        a, b = pat["row"]
        x1, x2 = pat["pair"]
        names = ("wide",) if inner_only else ("popping",)
        pts[f"{end}_{names[0]}_left"] = (x1, a * x1 + b)
        pts[f"{end}_{names[0]}_right"] = (x2, a * x2 + b)
        if pat["inner"]:
            i1, i2 = pat["inner"]
            pts[f"{end}_wide_left"] = (i1, a * i1 + b)
            pts[f"{end}_wide_right"] = (i2, a * i2 + b)
    out["pitch_points"] = {k: (round(float(x), 1), round(float(y), 1)) for k, (x, y) in pts.items()}

    try:
        H, err = B.compute_homography(out["pitch_points"])
    except ValueError:
        out["confidence"] = "failed"
        return out
    n = len(pts)
    out["check_m"] = round(err, 3) if n >= 5 else None
    if n >= 6 and err < 0.05:
        out["confidence"] = "high"
    elif n >= 5 and err < 0.10:
        out["confidence"] = "medium"
    elif n == 4:
        out["confidence"] = "low"       # 4 points always fit exactly: nothing to check against
    else:
        out["confidence"] = "failed"     # points disagree: probably a wrong line
    if debug:
        out["_debug"].update(far=far, near=near)
    return out


def draw(video_path, result: dict, out_path) -> str:
    """Background frame with the detected crease points, for checking by eye."""
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    for name, (x, y) in result["pitch_points"].items():
        col = (0, 200, 255) if "popping" in name else (255, 120, 0)
        cv2.drawMarker(frame, (int(x), int(y)), col, cv2.MARKER_CROSS, 22, 2)
    cv2.putText(frame, f"auto crease: {result['confidence']}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), frame)
    return str(out_path)


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Detect crease points automatically")
    ap.add_argument("video")
    a = ap.parse_args()
    r = detect(a.video)
    print(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=2))
