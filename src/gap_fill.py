"""
src/gap_fill.py
---------------
Fills short gaps in the ball's path where the detector missed the ball, using the video itself.

Why: the YOLO model sometimes loses the ball for a few frames, most often right after the bounce
(the ball is blurred, small, or in front of the batter's pads). Without points after the bounce,
the bounce can't be found, so the whole delivery gets no result.

How (no training, no extra model):
1. Take every short ball track the detector produced (3+ points).
2. Cut a small picture of the ball (a template) from its most confident detections.
3. Step one frame past each end of the track (and through gaps inside it), and look for the
   template near where the ball can be:
   - sideways: close to where its sideways motion predicts (a bounce changes the ball's up/down
     direction on screen, not its sideways direction), and
   - up/down: anywhere within the distance the ball can travel at its speed.
4. Accept a match only if it looks like the ball (normalised correlation >= MIN_SCORE) AND
   something moved there (the same spot two frames earlier looks different), so the crease,
   stumps or a logo can't be picked. Stop after two misses in a row, or after MAX_EXTEND frames.

The filled points are added as weak detections (confidence FILL_CONF): they can extend a track
but never start one, so they can't create a ball path on their own.
"""

from __future__ import annotations

import numpy as np
import cv2

import ball_track as T

MAX_EXTEND = 6        # frames to look past each end of a track
MAX_INNER_GAP = 4     # longest gap inside a track that is filled
MIN_SCORE = 0.55      # normalised correlation needed to accept a match (1.0 = identical)
MIN_MOTION = 10.0     # mean grey-level change at the spot vs two frames before (static things ~0-5)
FILL_CONF = 0.051     # confidence given to filled points (just above the tracker's follow threshold)


def _read_gray(video) -> list:
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def _patch(img, x, y, r):
    x, y = int(round(x)), int(round(y))
    h, w = img.shape
    if x - r < 0 or y - r < 0 or x + r + 1 > w or y + r + 1 > h:
        return None
    return img[y - r:y + r + 1, x - r:x + r + 1]


def _det_at(dets, f, xy):
    """The detection (x, y, conf, w, h) in frame f at position xy, if any."""
    for d in dets.get(f, []):
        if abs(d[0] - xy[0]) < 1.0 and abs(d[1] - xy[1]) < 1.0:
            return d
    return None


def _template(frames, dets, track):
    """Average ball picture from the track's most confident detections, and its half-size."""
    found = [(d[2], f, d) for f in track if (d := _det_at(dets, f, track[f])) is not None and f < len(frames)]
    if not found:
        return None, 0
    found.sort(reverse=True)
    size = float(np.median([max(d[3], d[4]) for _, _, d in found[:5]]))
    r = int(np.clip(round(0.9 * size), 5, 14))
    patches = [p.astype(np.float32) for _, f, d in found[:3] if (p := _patch(frames[f], d[0], d[1], r)) is not None]
    if not patches:
        return None, 0
    return np.mean(patches, axis=0), r


def _search(frames, f, tmpl, r, x_pred, y_last, rx, ry, motion_ref):
    """Best template match in frame f inside the window; None if it isn't clearly the ball."""
    img = frames[f]
    h, w = img.shape
    x0, x1 = int(max(0, x_pred - rx - r)), int(min(w, x_pred + rx + r + 1))
    y0, y1 = int(max(0, y_last - ry - r)), int(min(h, y_last + ry + r + 1))
    if x1 - x0 <= 2 * r + 1 or y1 - y0 <= 2 * r + 1:
        return None
    win = img[y0:y1, x0:x1].astype(np.float32)
    res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
    order = np.argsort(res, axis=None)[::-1][:12]
    for idx in order:
        yy, xx = np.unravel_index(idx, res.shape)
        score = float(res[yy, xx])
        if score < MIN_SCORE:
            return None
        cx, cy = x0 + xx + r, y0 + yy + r
        if motion_ref is not None and 0 <= motion_ref < len(frames):
            a, b = _patch(img, cx, cy, r), _patch(frames[motion_ref], cx, cy, r)
            if a is None or b is None or float(np.mean(cv2.absdiff(a, b))) < MIN_MOTION:
                continue          # nothing moved here: a line, a stump or a logo
        return float(cx), float(cy), score
    return None


def _extend(frames, track, tmpl, r, direction):
    """Grow a track past one end, frame by frame. Returns {frame: (x, y, score)}."""
    fs = sorted(track)
    if len(fs) < 2:
        return {}
    ends = fs[-2:] if direction > 0 else fs[:2][::-1]
    (fa, fb) = ends
    pa, pb = np.array(track[fa]), np.array(track[fb])
    v = (pb - pa) / (fb - fa)                  # pixels per frame, in the direction of travel
    speed = float(np.linalg.norm(v))
    added, last_f, last = {}, fb, pb
    misses, f = 0, fb
    while misses < 2 and abs(f - fb) < MAX_EXTEND:
        f += direction
        if f < 0 or f >= len(frames):
            break
        dt = abs(f - last_f)
        x_pred = last[0] + v[0] * (f - last_f)
        rx = max(10.0, 0.6 * abs(v[0]) * dt + 6.0)
        ry = max(18.0, 1.6 * speed * dt + 8.0)
        hit = _search(frames, f, tmpl, r, x_pred, last[1], rx, ry, f - 2 * direction)
        if hit is None:
            misses += 1
            continue
        added[f] = hit
        new = np.array(hit[:2])
        v = np.array([(new[0] - last[0]) / (f - last_f), v[1]])   # keep sideways speed up to date
        last_f, last, misses = f, new, 0
    return added


def _fill_inside(frames, track, tmpl, r):
    """Fill gaps of up to MAX_INNER_GAP frames inside a track (straight line between the ends)."""
    fs = sorted(track)
    added = {}
    for a, b in zip(fs, fs[1:]):
        if not 1 < b - a <= MAX_INNER_GAP + 1:
            continue
        pa, pb = np.array(track[a]), np.array(track[b])
        step = float(np.linalg.norm(pb - pa)) / (b - a)
        for f in range(a + 1, b):
            p = pa + (pb - pa) * (f - a) / (b - a)
            hit = _search(frames, f, tmpl, r, p[0], p[1], max(8.0, 0.5 * step), max(12.0, step), f - 2)
            if hit is not None:
                added[f] = hit
    return added


def fill_gaps(video, dets: dict) -> tuple[dict, dict]:
    """
    Returns (detections with the filled points added, {frame: (x, y, score)} of what was added).
    `dets` is {frame: [(x, y, conf, w, h)]} in the video's own pixels.
    """
    frames = _read_gray(video)
    if not frames:
        return dets, {}
    # only tracks that move like a ball in flight: smooth (at most one sharp turn, the bounce)
    # and actually moving; chains of random false detections are left alone
    tracks = [t for t in T.all_tracks(dets, min_len=3)
              if T._smoothness(t) >= 0.5 and T._speed(t) >= 3.0]
    out = {f: list(v) for f, v in dets.items()}
    filled = {}
    for track in tracks:
        tmpl, r = _template(frames, dets, track)
        if tmpl is None:
            continue
        size = 2 * r / 1.8
        new = {}
        new.update(_fill_inside(frames, track, tmpl, r))
        new.update(_extend(frames, track, tmpl, r, +1))
        new.update(_extend(frames, track, tmpl, r, -1))
        for f, (x, y, s) in new.items():
            if any(abs(d[0] - x) < 6 and abs(d[1] - y) < 6 for d in out.get(f, [])):
                continue          # the detector already has the ball there
            out.setdefault(f, []).append((x, y, FILL_CONF, size, size))
            filled[f] = (x, y, s)
    return out, filled
