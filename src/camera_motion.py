"""
src/camera_motion.py — follow the TV camera's pan and zoom, so every frame can be mapped
back onto one reference frame.

Why: broadcast cameras usually zoom in right after the ball is released, so the bounce
happens while the camera is moving. The crease points (and so the pitch homography) are
found on the still frames before release. A ball position seen in a zoomed frame must first
be moved back into that reference frame, otherwise its distance down the pitch is wrong.

How:
1. For each pair of neighbouring frames, find matching corner features (ORB) on the
   ground only (grass and pitch colours), so players, the ball and the TV graphics
   (name strip, logo) don't count.
2. Fit a homography between the two frames with RANSAC (it ignores the bad matches).
   The ground is a flat plane, so a homography describes the camera change exactly.
3. Chain the steps: G[t] maps frame t onto the reference frame.

If a step can't be fitted (a camera cut, too few matches) the chain stops there; frames after
that are marked as not usable (None).
"""

from __future__ import annotations

import cv2
import numpy as np

WORK_W = 960            # frames are shrunk to this width for speed


def ground_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like grass or the pitch (not players, sky, crowd or TV graphics)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    grass = (h >= 28) & (h <= 90) & (s >= 40) & (v >= 40)
    pitch = (h >= 8) & (h <= 30) & (s >= 25) & (s <= 170) & (v >= 90)
    m = (grass | pitch).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.erode(m, np.ones((9, 9), np.uint8))       # keep away from the edges of players
    return m


def _features(orb, frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)   # lift the faint grass texture
    return orb.detectAndCompute(g, ground_mask(frame))


def step_homography(kp1, des1, kp2, des2, min_inliers: int = 25):
    """Homography mapping frame 2 onto frame 1, or (None, 0) if it can't be trusted."""
    if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = bf.knnMatch(des2, des1, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < min_inliers:
        return None, len(good)
    src = np.float32([kp2[m.queryIdx].pt for m in good])
    dst = np.float32([kp1[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if H is None or n_in < min_inliers:
        return None, n_in
    return H, n_in


def track_camera(video_path, ref: int = 0, last: int | None = None, progress=None) -> dict:
    """
    Camera path for one clip.

    Returns {"G": {frame: 3x3 matrix mapping that frame's pixels onto frame `ref`, or None},
             "inliers": {frame: matches that agreed with the step}, "zoom": {frame: scale vs ref},
             "moved": True if the camera zoomed/panned noticeably}.
    Matrices are in full-resolution pixels. Frames before `ref` are not used.
    """
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    last = n - 1 if last is None else min(last, n - 1)
    s = WORK_W / W
    S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    orb = cv2.ORB_create(3000, fastThreshold=10)
    G, inl, zoom = {}, {}, {}
    prev = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref)
    acc = np.eye(3)
    broken = False
    for f in range(ref, last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp, des = _features(orb, small)
        if prev is None:
            G[f], inl[f] = np.eye(3), len(kp)
        elif broken:
            G[f], inl[f] = None, 0
        else:
            Hs, k = step_homography(prev[0], prev[1], kp, des)
            if Hs is None:
                broken = True
                G[f], inl[f] = None, k
            else:
                acc = acc @ (Si @ Hs @ S)          # frame f -> frame f-1 -> ... -> ref
                acc /= acc[2, 2]
                G[f], inl[f] = acc.copy(), k
        if G[f] is not None:
            zoom[f] = float(np.sqrt(abs(np.linalg.det(G[f][:2, :2]))))
        prev = (kp, des)
        if progress:
            progress((f - ref + 1) / (last - ref + 1))
    cap.release()
    zs = [z for z in zoom.values()]
    moved = bool(zs) and (max(zs) / min(zs) > 1.05)
    return {"G": G, "inliers": inl, "zoom": zoom, "moved": moved, "ref": ref}


def to_reference(G: dict, points: dict) -> dict:
    """Move {frame: (x, y)} ball positions into the reference frame. Frames the camera path
    doesn't cover are dropped."""
    out = {}
    for f, (x, y) in points.items():
        M = G.get(int(f))
        if M is None:
            continue
        p = M @ np.array([x, y, 1.0])
        out[f] = (float(p[0] / p[2]), float(p[1] / p[2]))
    return out


def from_reference(G: dict, frame: int, pts) -> np.ndarray:
    """Reference-frame pixels -> pixels in `frame` (for drawing on the video)."""
    M = G.get(int(frame))
    if M is None:
        return None
    P = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(P, np.linalg.inv(M)).reshape(-1, 2)
