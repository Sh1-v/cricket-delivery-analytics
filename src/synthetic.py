"""
src/synthetic.py
----------------
Makes a FAKE end-on delivery with a known bounce point, so we can test the
bounce + homography code before (and alongside) real broadcast clips.

What it does:
- Simulates a ball in 3D (release, gravity, bounce, rebound).
- Projects it through a simple pinhole camera placed high behind the bowler.
- Renders a basic video (green field, pitch strip, creases, stumps, ball).
- Writes an annotation JSON in the same format as click_tool.py, with small random
  "click" errors added, plus the TRUE bounce point for measuring accuracy.

Important for the report: this checks that the maths and code are correct.
It does NOT prove accuracy on real broadcasts (no motion blur, camera shake,
compression, or zoom). The physics numbers below are rough, illustrative values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from bounce import (PITCH_LENGTH, PITCH_WIDTH, POPPING_OFFSET, RETURN_OFFSET,
                    STUMPS_HALF_WIDTH, PITCH_POINTS, save_annotation)

G = 9.81
IMG_W, IMG_H = 1280, 720


class Camera:
    """Pinhole camera high behind the bowler's stumps, looking down the pitch."""

    def __init__(self, behind_m=55.0, height_m=9.0, look_at=(0.0, 8.5, 0.0), f_px=None):
        self.C = np.array([0.0, PITCH_LENGTH + behind_m, height_m])
        fwd = np.array(look_at) - self.C
        self.fwd = fwd / np.linalg.norm(fwd)
        self.right = np.array([1.0, 0.0, 0.0])              # +x world = right on screen
        up = np.cross(self.fwd, self.right)
        self.up = up / np.linalg.norm(up)
        self.f = f_px if f_px else self._auto_focal()

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, dtype=float)) - self.C
        d = P @ self.fwd
        u = self.f * (P @ self.right) / d + IMG_W / 2
        v = -self.f * (P @ self.up) / d + IMG_H / 2
        return np.stack([u, v], axis=1)

    def _auto_focal(self):
        # Choose zoom so the pitch (plus a margin) fills ~80% of the frame height
        self.f = 1.0
        ends = self.project([[0, -1.5, 0], [0, PITCH_LENGTH + 1.5, 0]])
        return 0.8 * IMG_H / abs(ends[0, 1] - ends[1, 1])


def simulate_ball(bounce_xy, speed=38.0, release=(0.3, PITCH_LENGTH - 1.5, 2.2),
                  restitution=0.5, speed_kept=0.88, dt=0.0005):
    """
    3D path of a delivery that bounces at bounce_xy = (x, y) on the pitch.
    Returns arrays (t, X, Y, Z) from release until the ball passes the stumps,
    and the bounce time.
    """
    x0, y0, z0 = release
    xb, yb = bounce_xy
    t_b = (y0 - yb) / speed
    vx = (xb - x0) / t_b
    vz0 = (0.5 * G * t_b ** 2 - z0) / t_b          # so that z(t_b) = 0
    t = np.arange(0, t_b + (yb + 0.5) / (speed * speed_kept), dt)
    X = np.where(t <= t_b, x0 + vx * t, xb + vx * speed_kept * (t - t_b))
    Y = np.where(t <= t_b, y0 - speed * t, yb - speed * speed_kept * (t - t_b))
    vz_impact = vz0 - G * t_b
    ta = t - t_b
    Z = np.where(t <= t_b, z0 + vz0 * t - 0.5 * G * t ** 2,
                 -restitution * vz_impact * ta - 0.5 * G * ta ** 2)
    return t, X, Y, np.maximum(Z, 0.0), t_b


def make_synthetic_clip(out_dir, clip_id="synthetic_001", bounce_xy=(0.1, 6.0), fps=25,
                        click_noise_px=1.5, seed=0, render_video=True):
    """Render the video + annotation JSON. Returns (video_path or None, json_path)."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = Camera()
    t, X, Y, Z, t_b = simulate_ball(bounce_xy)

    # Sample the continuous path at the video frame rate, with a random phase so the
    # bounce falls between two frames (as it does in real footage).
    lead_in = 8                                     # frames before release (run-up)
    phase = rng.uniform(0, 1 / fps)
    frame_times = np.arange(-lead_in / fps + phase, t[-1], 1 / fps)
    ball = {}
    for k, ft in enumerate(frame_times):
        if ft < 0:
            continue
        P = [np.interp(ft, t, X), np.interp(ft, t, Y), np.interp(ft, t, Z) + 0.036]
        u, v = cam.project(P)[0]
        ball[k] = (u + rng.normal(0, click_noise_px), v + rng.normal(0, click_noise_px))

    pitch_names = ["far_popping_left", "far_popping_right", "near_popping_left", "near_popping_right"]
    pitch_points = {}
    for n in pitch_names:
        u, v = cam.project([[*PITCH_POINTS[n], 0.0]])[0]
        pitch_points[n] = (u + rng.normal(0, click_noise_px), v + rng.normal(0, click_noise_px))

    ann = {
        "clip_id": clip_id,
        "video": f"{clip_id}.mp4",
        "fps": fps,
        "frame_size": [IMG_W, IMG_H],
        "pitch_frame": 0,
        "pitch_points": pitch_points,
        "ball": ball,
        "true_bounce_m": [float(bounce_xy[0]), float(bounce_xy[1])],
        "true_bounce_frame": float((t_b + lead_in / fps - phase) * fps),
        "note": "SYNTHETIC test clip with simulated click noise",
    }
    json_path = out_dir / f"{clip_id}.json"
    save_annotation(ann, json_path)

    video_path = None
    if render_video:
        video_path = out_dir / f"{clip_id}.mp4"
        _render(cam, frame_times, t, X, Y, Z, fps, video_path)
    return video_path, json_path


def _render(cam, frame_times, t, X, Y, Z, fps, path):
    bg = np.full((IMG_H, IMG_W, 3), (60, 130, 55), np.uint8)       # grass (BGR)
    hw = PITCH_WIDTH / 2
    strip = cam.project([[-hw, -2, 0], [hw, -2, 0], [hw, PITCH_LENGTH + 2, 0], [-hw, PITCH_LENGTH + 2, 0]])
    cv2.fillPoly(bg, [strip.astype(np.int32)], (150, 200, 215))     # pitch strip

    def seg(a, b, col=(255, 255, 255), th=2):
        p = cam.project([a, b]).astype(int)
        cv2.line(bg, tuple(p[0]), tuple(p[1]), col, th, cv2.LINE_AA)

    for y0, s in ((0.0, 1), (PITCH_LENGTH, -1)):
        yp = y0 + s * POPPING_OFFSET
        seg((-hw - 0.4, yp, 0), (hw + 0.4, yp, 0))
        seg((-RETURN_OFFSET, y0, 0), (RETURN_OFFSET, y0, 0))
        for xr in (-RETURN_OFFSET, RETURN_OFFSET):
            seg((xr, y0 - s * 0.6, 0), (xr, yp, 0))
        for xs in (-STUMPS_HALF_WIDTH, 0.0, STUMPS_HALF_WIDTH):
            seg((xs, y0, 0), (xs, y0, 0.711), (40, 220, 235), 3)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (IMG_W, IMG_H))
    for ft in frame_times:
        frame = bg.copy()
        if ft >= 0:
            P = np.array([np.interp(ft, t, X), np.interp(ft, t, Y), np.interp(ft, t, Z) + 0.036])
            u, v = cam.project(P)[0]
            r = max(2, int(round(cam.f * 0.036 / np.linalg.norm(P - cam.C))))
            cv2.circle(frame, (int(round(u)), int(round(v))), r, (245, 245, 245), -1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Make a synthetic test delivery.")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--bounce-y", type=float, default=6.0, help="metres from batter's stumps")
    ap.add_argument("--bounce-x", type=float, default=0.1)
    ap.add_argument("--fps", type=float, default=25)
    a = ap.parse_args()
    v, j = make_synthetic_clip(a.out, bounce_xy=(a.bounce_x, a.bounce_y), fps=a.fps)
    print("Wrote", v, j)
