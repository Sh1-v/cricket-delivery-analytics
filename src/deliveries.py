"""
src/deliveries.py
-----------------
One long video (an over, a spell, a highlights package) -> one short clip per delivery.

How a delivery is found
  1. Camera cuts: a big change between two consecutive frames (pixels or colours) starts a new shot.
  2. A shot is a "delivery view" when it lasts at least 1.2 s and, during its first second, the
     middle of the picture is mostly pitch-coloured (the tan strip seen from behind the bowler).
     Close-ups, crowd shots, umpires and graphics fail this test.
  3. If the ball detector has already run on the long video, the shot must also contain a ball
     flight found by the tracker (removes e.g. a side-on replay of the pitch).

Each delivery is then saved as data/clips/<clip>_dNN.mp4 and goes through the normal pipeline.
The crease is found per delivery, because the camera zoom can change between deliveries.

Known limits (say so in the report)
  - Replays filmed from behind the bowler look like deliveries, so the same ball can appear twice.
  - If the camera zooms during the delivery, the crease points from the start of the shot no longer
    fit at the bounce, so that delivery's length is unreliable.

Command line:
    python src/deliveries.py data/clips/clip_006.mp4     # lists the deliveries it finds
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

LONG_SECONDS = 20.0      # longer than this = treated as a long video with several deliveries
MIN_SHOT = 30            # frames (1.2 s at 25 fps)
MAX_DELIVERY = 200       # frames kept per delivery (8 s at 25 fps): run-up, ball, shot
PITCH_SHARE_MIN = 0.40   # share of the centre of the picture that must look like pitch


def video_info(path) -> tuple:
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return n, fps


def is_long(path) -> bool:
    n, fps = video_info(path)
    return n / fps > LONG_SECONDS


def thumbnails(path, size=(96, 54), progress=None) -> np.ndarray:
    """Every frame shrunk to a thumbnail: enough to see cuts and the pitch, fast to compare."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
        if progress and len(out) % 250 == 0:
            progress(min(len(out) / n, 1.0))
    cap.release()
    return np.array(out)


def find_shots(th: np.ndarray, pixel_jump=25.0, colour_jump=0.35) -> list:
    """Split the video into shots at camera cuts. Returns [(first_frame, last_frame), ...]."""
    if len(th) < 2:
        return [(0, len(th) - 1)]
    t = th.astype(np.float32)
    d = np.abs(t[1:] - t[:-1]).mean(axis=(1, 2, 3))

    def hist(f):
        h = cv2.calcHist([f], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        return cv2.normalize(h, h).flatten()
    H = [hist(f) for f in th]
    hd = np.array([cv2.compareHist(H[i], H[i + 1], cv2.HISTCMP_BHATTACHARYYA) for i in range(len(H) - 1)])
    cuts = [i + 1 for i in range(len(d)) if d[i] > pixel_jump or hd[i] > colour_jump]
    shots, a = [], 0
    for c in cuts + [len(th)]:
        if c > a:
            shots.append((a, c - 1))
        a = c
    return shots


def pitch_share(frame) -> float:
    """Share of the centre strip that looks like the pitch (tan, not grass), ignoring black side bars."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(int)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h = hue.shape[0]
    green = (hue >= 30) & (hue <= 90) & (sat > 40)
    tan = ~green & (val > 100) & (sat < 130) & ((hue <= 30) | (sat < 35))
    cols = np.where(val.mean(axis=0) > 25)[0]
    if len(cols) < 10:
        return 0.0
    x0, x1 = cols[0], cols[-1] + 1
    w = x1 - x0
    return float(tan[int(h * 0.35):int(h * 0.95), x0 + int(w * 0.40):x0 + int(w * 0.60)].mean())


def find_deliveries(path, dets: dict | None = None, progress=None) -> list:
    """
    Delivery shots in a long video: [{"start", "end", "pitch_share", "ball_points"}].
    dets: optional detections for the whole video ({frame: [(x, y, conf, w, h), ...]}).
    """
    th = thumbnails(path, progress=progress)
    found = []
    for a, b in find_shots(th):
        if b - a + 1 < MIN_SHOT:
            continue
        share = float(np.median([pitch_share(th[i]) for i in range(a + 2, min(b, a + 26), 3)]))
        if share < PITCH_SHARE_MIN:
            continue
        end = min(b, a + MAX_DELIVERY - 1)
        item = {"start": int(a), "end": int(end), "pitch_share": round(share, 2), "ball_points": None}
        if dets is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import ball_track as T
            track = T.track_ball({k - a: v for k, v in dets.items() if a <= k <= end})
            item["ball_points"] = len(track)
            if len(track) < 6:
                continue
        found.append(item)
    return found


def write_clips(path, deliveries: list, out_dir, prefix: str, progress=None) -> list:
    """Save each delivery as its own .mp4 (one pass through the long video). Returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    paths = [out_dir / f"{prefix}_d{k + 1:02d}.mp4" for k in range(len(deliveries))]
    writers = {}
    last = max((d["end"] for d in deliveries), default=-1)
    i = 0
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        for k, d in enumerate(deliveries):
            if d["start"] <= i <= d["end"]:
                if k not in writers:
                    writers[k] = cv2.VideoWriter(str(paths[k]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writers[k].write(f)
            elif i > d["end"] and k in writers:
                writers.pop(k).release()
        if progress and i % 250 == 0:
            progress(min(i / n, 1.0))
        i += 1
    for wr in writers.values():
        wr.release()
    cap.release()
    return paths


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    v = Path(sys.argv[1])
    n, fps = video_info(v)
    print(f"{v.name}: {n} frames, {n / fps:.0f} s")
    for k, d in enumerate(find_deliveries(v)):
        print(f"  delivery {k + 1:2d}: {d['start'] / fps:6.1f} s - {d['end'] / fps:6.1f} s  "
              f"(pitch share {d['pitch_share']:.2f})")
    print("Split and analyse them in the dashboard's Long videos tab.")
