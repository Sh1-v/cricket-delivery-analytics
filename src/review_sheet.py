"""
src/review_sheet.py — pictures of the hand labels in data/annotations/truth, so the team can
check them by eye: frame 0 with the marked crease points, and a close-up of every marked ball
position (red ring). Writes data/output/review/<clip>.jpg.

    python src/review_sheet.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def sheet(clip_id, clips_dir=None, out_dir=None):
    clips_dir = Path(clips_dir or ROOT / "data" / "clips")
    out_dir = Path(out_dir or ROOT / "data" / "output" / "review")
    t = json.loads((ROOT / "data" / "annotations" / "truth" / f"{clip_id}.json").read_text())
    ball = {int(k): v for k, v in t["ball"].items()}
    cap = cv2.VideoCapture(str(clips_dir / f"{clip_id}.mp4"))
    frames, i, need = {}, 0, {0, *ball}
    while need - set(frames):
        ok, f = cap.read()
        if not ok:
            break
        if i in need:
            frames[i] = f
        i += 1
    f0 = frames[0].copy()
    for name, (x, y) in t["pitch_points"].items():
        cv2.drawMarker(f0, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
        cv2.putText(f0, name.replace("_", " "), (int(x) + 8, int(y) - 8), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    W = 1440
    top = cv2.resize(f0, (W, int(f0.shape[0] * W / f0.shape[1])))
    tiles = []
    for fr in sorted(ball):
        x, y = ball[fr]
        h = 40
        crop = np.zeros((2 * h, 2 * h, 3), np.uint8)
        img = frames[fr]
        x0, y0 = int(x) - h, int(y) - h
        ys, xs, ye, xe = max(0, y0), max(0, x0), min(img.shape[0], y0 + 2 * h), min(img.shape[1], x0 + 2 * h)
        crop[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
        crop = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_CUBIC)
        cv2.circle(crop, (90, 90), 16, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(crop, f"frame {fr}", (6, 18), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
    strip = np.hstack(tiles)
    strip = cv2.copyMakeBorder(strip, 0, 0, 0, max(0, W - strip.shape[1]), cv2.BORDER_CONSTANT)[:, :W]
    head = np.zeros((40, W, 3), np.uint8)
    cv2.putText(head, f"{clip_id}  {t.get('bowler') or ''}  -  yellow crosses: crease points; red rings: ball "
                f"(should sit on the ball, not its shadow)", (10, 27), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{clip_id}.jpg"
    cv2.imwrite(str(out), np.vstack([head, top, strip]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


if __name__ == "__main__":
    for p in sorted((ROOT / "data" / "annotations" / "truth").glob("*.json")):
        print(sheet(p.stem, *sys.argv[1:2]))
