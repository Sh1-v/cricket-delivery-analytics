"""
src/ball_track.py
-----------------
Uses a trained ball detector to TRACK the ball through a delivery clip, then
checks it against the positions you clicked by hand.

Steps
1. detect_video: run the YOLO model on every frame -> list of candidate boxes.
2. track_ball: pick one ball per frame. Starting from confident detections (earliest
   first), it follows the ball frame by frame, predicting where it should be next from its
   recent speed and only accepting a detection close to that prediction. This
   throws away false detections (white shoes, logos, a ball in the crowd...).
3. compare_to_clicks: how often the tracker found the ball in the frames you
   clicked, and how many pixels away it was.
4. The tracked positions can go straight into bounce.analyse_clip, replacing the
   manual clicks: that's the fully automatic pipeline.
"""

from __future__ import annotations

import numpy as np
import cv2


def detect_video(model, clip_path, conf=0.05, imgsz=1280, ball_class=0, device=None) -> dict:
    """
    Run an Ultralytics YOLO model on every frame.
    Returns {frame_index: [(x, y, conf, w, h), ...]} (box centres in pixels).
    A low conf keeps weak detections; the tracker filters them afterwards.
    """
    dets = {}
    cap = cv2.VideoCapture(str(clip_path))
    f = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        kw = dict(conf=conf, imgsz=imgsz, verbose=False, classes=[ball_class])
        if device is not None:
            kw["device"] = device
        boxes = model.predict(frame, **kw)[0].boxes
        dets[f] = [(float(x), float(y), float(c), float(w), float(h))
                   for (x, y, w, h), c in zip(boxes.xywh.tolist(), boxes.conf.tolist())]
    cap.release()
    return dets


def _follow(dets, f0, i0, gate_px, follow_conf, max_gap, used):
    """Grow one track forwards and backwards from detection i0 in frame f0."""
    track = {f0: dets[f0][i0][:2]}
    used.add((f0, i0))
    for direction in (+1, -1):
        hist = [(f0, np.array(dets[f0][i0][:2]))]
        f, gap = f0, 0
        while gap <= max_gap:
            f += direction
            if f not in dets:
                break
            last_f, last = hist[-1]
            if len(hist) >= 2:
                (fa, pa), (fb, pb) = hist[-2], hist[-1]
                vel = (pb - pa) / (fb - fa)
                pred = pb + vel * (f - fb)
                speed = float(np.linalg.norm(vel))
            else:
                # speed not known yet (first step from the seed): allow a bigger step, since a
                # fast ball (right after the bounce, or close to the camera) moves 70+ px a frame
                pred, speed = last, 0.6 * gate_px
            gate = gate_px * (1 + gap)
            # Distance to the prediction, OR (for the sudden turn at the bounce) a step
            # from the last position no bigger than the ball's recent speed allows.
            cands = []
            for j, d in enumerate(dets[f]):
                if d[2] < follow_conf or (f, j) in used:
                    continue
                p = np.array(d[:2])
                d_pred = np.linalg.norm(p - pred)
                d_last = np.linalg.norm(p - last)
                step_ok = d_last <= (1.5 * speed + gate_px) * abs(f - last_f)
                if d_pred <= gate or step_ok:
                    cands.append((min(d_pred, d_last), j, d))
            if cands:
                _, j, d = min(cands, key=lambda c: c[0] - 40 * c[2][2])  # near + confident
                track[f] = d[:2]
                used.add((f, j))
                hist.append((f, np.array(d[:2])))
                gap = 0
            else:
                gap += 1
    return {f: (float(x), float(y)) for f, (x, y) in sorted(track.items())}


def _speed(track: dict) -> float:
    """Median pixels per frame along a track."""
    fs = sorted(track)
    steps = [np.hypot(track[b][0] - track[a][0], track[b][1] - track[a][1]) / (b - a)
             for a, b in zip(fs, fs[1:])]
    return float(np.median(steps)) if steps else 0.0


def merge_duplicates(dets: dict, radius_px: float = 10.0) -> dict:
    """The detector sometimes puts two boxes on one ball a few pixels apart; keep the most
    confident one, so one ball doesn't turn into two competing tracks."""
    out = {}
    for f, ds in dets.items():
        keep = []
        for d in sorted(ds, key=lambda d: -d[2]):
            if all((d[0] - k[0]) ** 2 + (d[1] - k[1]) ** 2 > radius_px ** 2 for k in keep):
                keep.append(d)
        out[f] = keep
    return out


def drop_static(dets: dict, radius_px: float = 4.0, min_frames: int = 4) -> dict:
    """
    Remove detections that sit in the same spot in many frames: logos, stumps, shoes, a
    spare ball by the boundary. A ball in flight never stays put, and without this the
    tracker can link the real ball to one of them (a fast ball allows big jumps).
    A detection is static when at least `min_frames` OTHER frames have a detection within
    `radius_px` of it.
    """
    cell = radius_px
    grid = {}
    for f, ds in dets.items():
        for d in ds:
            grid.setdefault((int(d[0] // cell), int(d[1] // cell)), []).append((f, d[0], d[1]))
    out = {}
    for f, ds in dets.items():
        keep = []
        for d in ds:
            cx, cy = int(d[0] // cell), int(d[1] // cell)
            frames = set()
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for (g, x, y) in grid.get((gx, gy), ()):
                        if g != f and (x - d[0]) ** 2 + (y - d[1]) ** 2 <= radius_px ** 2:
                            frames.add(g)
            if len(frames) < min_frames:
                keep.append(d)
        out[f] = keep
    return out


def all_tracks(dets: dict, gate_px=60.0, min_conf=0.08, follow_conf=0.05, max_gap=3, min_len=4) -> list:
    """Every separate ball track in the clip (the delivery, the ball rolling back, ...)."""
    dets = drop_static(merge_duplicates(dets))
    # Seeds: confident detections first, then in TIME order, so a track grows forward through the
    # delivery in one piece (seeding the single most confident box first can split the ball's
    # path at the bounce, where it changes direction fastest). Every detection can start a track.
    seeds = sorted((d[2] < 0.3, f, -d[2], i) for f in dets for i, d in enumerate(dets[f]) if d[2] >= min_conf)
    used, tracks = set(), []
    for _, f0, _, i0 in seeds:
        if (f0, i0) in used:
            continue
        t = _follow(dets, f0, i0, gate_px, follow_conf, max_gap, used)
        if len(t) >= min_len:
            tracks.append(t)
    return tracks


def _path_length(track: dict) -> float:
    """Total pixels the ball travels along the track."""
    fs = sorted(track)
    return float(sum(np.hypot(track[b][0] - track[a][0], track[b][1] - track[a][1]) for a, b in zip(fs, fs[1:])))


def _peak_speed(track: dict, window: int = 4) -> float:
    """Fastest stretch of a track: highest median speed over `window` consecutive steps."""
    fs = sorted(track)
    steps = [np.hypot(track[b][0] - track[a][0], track[b][1] - track[a][1]) / (b - a)
             for a, b in zip(fs, fs[1:])]
    if len(steps) < window:
        return float(np.median(steps)) if steps else 0.0
    return float(max(np.median(steps[i:i + window]) for i in range(len(steps) - window + 1)))


def _smoothness(track: dict) -> float:
    """
    Share of points where the ball keeps a steady velocity (small acceleration).
    A real ball moves smoothly (one sharp turn at the bounce is fine); a chain of
    random false detections jumps around and scores low.
    """
    fs = sorted(track)
    if len(fs) < 3:
        return 0.0
    good = 0
    for a, b, c in zip(fs, fs[1:], fs[2:]):
        pa, pb, pc = (np.array(track[k]) for k in (a, b, c))
        v1, v2 = (pb - pa) / (b - a), (pc - pb) / (c - b)
        accel = np.linalg.norm(v2 - v1)
        if accel <= max(10.0, 0.5 * max(np.linalg.norm(v1), np.linalg.norm(v2))):
            good += 1
    return good / (len(fs) - 2)


def _window_smoothness(track: dict, n: int = 8) -> float:
    """Smoothness of the smoothest stretch of `n` points: a track that starts with the jerky
    arm swing (ball still in the hand) is still recognised as a delivery."""
    fs = sorted(track)
    if len(fs) <= n:
        return _smoothness(track)
    return max(_smoothness({f: track[f] for f in fs[i:i + n]}) for i in range(len(fs) - n + 1))


def track_ball(dets: dict, gate_px=60.0, min_conf=0.08, follow_conf=0.05, max_gap=3, min_len=4) -> dict:
    """
    Turn per-frame detections into ONE ball track {frame: (x, y)}: the delivery.

    A clip can contain several ball movements (the delivery, the ball rolling after the
    shot, a throw back to the bowler). We build every track, drop the jumpy ones (chains of
    false detections), and among the fast smooth ones keep the EARLIEST: clips start just
    before release, so the delivery is the first fast movement (later ones are the ball being
    fielded or thrown back).

    gate_px: how far (pixels) a detection may be from the predicted position.
    min_conf: weakest detection allowed to START a track.
    follow_conf: weakest detection allowed to CONTINUE a track.
    max_gap: frames the ball may go undetected before the track ends.
    min_len: shortest track worth keeping.
    """
    tracks = all_tracks(dets, gate_px, min_conf, follow_conf, max_gap, min_len)
    if not tracks:
        return {}
    smooth = [t for t in tracks if len(t) >= 6 and (_smoothness(t) >= 0.5 or _window_smoothness(t) >= 0.8)]
    if not smooth:
        return max(tracks, key=len)
    # Clips start just before release, so the delivery is the FIRST fast movement.
    peak = {id(t): _peak_speed(t) for t in smooth}
    fastest = max(peak.values())
    fast = [t for t in smooth if peak[id(t)] >= 0.5 * fastest]
    return min(fast, key=lambda t: min(t))


def compare_to_clicks(track: dict, clicks: dict, tol_px=15.0) -> dict:
    """
    Compare the automatic track with manual clicks (the ground truth).
    found_rate: share of clicked frames where the track is within tol_px of the click.
    mean_error_px: average distance in those found frames.
    extra_frames: tracked frames where you didn't click a ball (possible false positives,
                  or frames you skipped).
    """
    found, errs = 0, []
    for f, (cx, cy) in clicks.items():
        if f in track:
            e = float(np.hypot(track[f][0] - cx, track[f][1] - cy))
            if e <= tol_px:
                found += 1
                errs.append(e)
    n = len(clicks)
    return {
        "clicked_frames": n,
        "found": found,
        "found_rate": found / n if n else 0.0,
        "mean_error_px": float(np.mean(errs)) if errs else float("nan"),
        "tracked_frames": len(track),
        "extra_frames": len(set(track) - set(clicks)),
    }


def flight_segment(track: dict, clicks: dict | None = None) -> dict:
    """
    Keep only the part of the track during the delivery (release to batter).
    With clicks available we use the clicked frame range; otherwise the whole track.
    """
    if clicks:
        lo, hi = min(clicks), max(clicks)
        return {f: p for f, p in track.items() if lo <= f <= hi}
    return track


def write_detection_video(clip_path, dets: dict, track: dict, out_path, clicks: dict | None = None):
    """Video with all detections (thin grey), the chosen track (orange) and clicks (green)."""
    cap = cv2.VideoCapture(str(clip_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    f = -1
    pts = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        for (x, y, c, bw, bh) in dets.get(f, []):
            cv2.rectangle(frame, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)),
                          (180, 180, 180), 1)
        if clicks and f in clicks:
            cv2.circle(frame, (int(clicks[f][0]), int(clicks[f][1])), 9, (60, 200, 60), 2)
        if f in track:
            pts.append((int(track[f][0]), int(track[f][1])))
        for k in range(1, len(pts)):
            cv2.line(frame, pts[k - 1], pts[k], (52, 104, 235), 2, cv2.LINE_AA)
        if f in track:
            cv2.circle(frame, pts[-1], 5, (52, 104, 235), -1)
        cv2.rectangle(frame, (0, 0), (w, 30), (20, 20, 20), -1)
        cv2.putText(frame, f"frame {f}  grey=detections  orange=track  green=your click",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.write(frame)
    cap.release()
    out.release()
    return str(out_path)
