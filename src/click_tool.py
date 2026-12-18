"""
src/click_tool.py
-----------------
Manual labelling tool for the bounce feasibility demo. Run it on your LAPTOP,
not Colab (Colab can't open OpenCV windows). It needs no GPU.

    python src/click_tool.py --clip data/clips/clip_001.mp4

It saves data/annotations/clip_001.json (small, safe to commit to GitHub),
autosaving after every click, so you can quit and resume any time.

STEP 1 - Pitch points (on one frame where the creases are clear)
    The tool asks for named points one at a time (see the prompt at the top).
    Left-click  = place the point
    s           = skip this point (not visible)
    d           = done (needs at least 4 points; 5-6 gives an accuracy check)
    [ / ]       = choose a different frame for clicking (back / forward 1 frame)

STEP 2 - Ball (one click per frame, on the CENTRE of the ball)
    Left-click  = ball centre; jumps to the next frame
    n           = no ball visible in this frame; next frame
    f           = skip forward 5 frames (e.g. through the run-up)
    b           = go back one frame and delete its point
    q           = save and quit

Tip: a magnifier follows the mouse so you can click the small ball precisely.
Track from release until the ball reaches the batter. The frames right before
and after the bounce matter most - don't skip those.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from bounce import PITCH_POINTS, load_annotation, save_annotation

# Order to ask for pitch points: the 4 popping-crease corners first (usually clearest)
PROMPT_ORDER = [
    "far_popping_left", "far_popping_right", "near_popping_left", "near_popping_right",
    "far_wide_left", "far_wide_right", "near_wide_left", "near_wide_right",
    "far_middle_stump_base", "near_middle_stump_base",
    "far_bowling_left", "far_bowling_right", "near_bowling_left", "near_bowling_right",
]
HELP = {
    "far_popping_left": "FAR end (top): LEFT corner - long crease line x OUTER left line (s if cut off)",
    "far_popping_right": "FAR end (top): RIGHT corner - long crease line x OUTER right line",
    "near_popping_left": "NEAR end (bottom): LEFT corner - long crease line x OUTER left line (s if cut off)",
    "near_popping_right": "NEAR end (bottom): RIGHT corner - long crease line x OUTER right line (s if cut off)",
    "far_wide_left": "FAR end: long crease line x INNER left line (s to skip, d if done)",
    "far_wide_right": "FAR end: long crease line x INNER right line (s to skip, d if done)",
    "near_wide_left": "NEAR end: long crease line x INNER left line (s to skip, d if done)",
    "near_wide_right": "NEAR end: long crease line x INNER right line (s to skip, d if done)",
    "far_middle_stump_base": "FAR end: bottom of the middle stump (s to skip if hidden)",
    "near_middle_stump_base": "NEAR end: bottom of the middle stump (s to skip if hidden)",
    "far_bowling_left": "FAR end: LEFT end of the bowling crease (line through the stumps)",
    "far_bowling_right": "FAR end: RIGHT end of the bowling crease",
    "near_bowling_left": "NEAR end: LEFT end of the bowling crease",
    "near_bowling_right": "NEAR end: RIGHT end of the bowling crease",
}


class Labeller:
    """All the tool's logic, kept separate from the window so it can be tested."""

    def __init__(self, n_frames: int, ann: dict):
        self.n_frames = n_frames
        self.ann = ann
        self.queue = [p for p in PROMPT_ORDER if p not in ann["pitch_points"]]
        self.mode = "pitch" if len(ann["pitch_points"]) < 4 else "ball"
        self.frame = ann.get("pitch_frame", 0) if self.mode == "pitch" else self._resume_frame()
        self.done = False
        self.warning = ""

    def check_pitch_points(self) -> str:
        """Catch the common mistakes: left/right swapped, or far/near swapped. Returns '' if OK."""
        pp = self.ann["pitch_points"]
        for end in ("far_popping", "near_popping", "far_wide", "near_wide", "far_bowling", "near_bowling"):
            l, r = pp.get(end + "_left"), pp.get(end + "_right")
            if l and r and l[0] >= r[0]:
                return f"{end.split('_')[0].upper()} end: LEFT point is to the right of RIGHT point. Click LEFT first, then RIGHT."
        fl, fr = pp.get("far_popping_left"), pp.get("far_popping_right")
        nl, nr = pp.get("near_popping_left"), pp.get("near_popping_right")
        if fl and fr and nl and nr:
            if (fl[1] + fr[1]) >= (nl[1] + nr[1]):
                return "FAR points must be the TOP end of the pitch, NEAR the bottom end."
            if (fr[0] - fl[0]) >= (nr[0] - nl[0]):
                return "The far end should look narrower than the near end. Check you used the OUTER lines at both ends."
        return ""

    def _resume_frame(self):
        if self.ann["ball"]:
            return min(max(self.ann["ball"]) + 1, self.n_frames - 1)
        return min(int(self.ann.get("start_frame", 0)), self.n_frames - 1)

    def prompt(self) -> str:
        if self.mode == "pitch" and self.warning:
            return "REDO: " + self.warning
        if self.mode == "pitch":
            n = len(self.ann["pitch_points"])
            if not self.queue:
                return f"Pitch points: {n} placed. Press d when done."
            return f"[{n} placed] Click {HELP[self.queue[0]]}  (s=skip, d=done, [ ]=change frame)"
        return (f"Frame {self.frame}/{self.n_frames - 1}  |  {len(self.ann['ball'])} ball points  |  "
                "click ball centre, n=no ball, f=+5, b=back, q=save+quit")

    def click(self, x: float, y: float):
        if self.mode == "pitch":
            if self.queue:
                self.warning = ""
                self.ann["pitch_points"][self.queue.pop(0)] = (x, y)
                self.ann["pitch_frame"] = self.frame
                if not self.queue:
                    self._start_ball()
        else:
            self.ann["ball"][self.frame] = (x, y)
            self._step(1)

    def key(self, k: str):
        if self.mode == "pitch":
            if k == "s" and self.queue:
                self.queue.pop(0)
                if not self.queue:
                    self._start_ball()
            elif k == "d":
                self._start_ball()
            elif k == "[":
                self.frame = max(0, self.frame - 1)
            elif k == "]":
                self.frame = min(self.n_frames - 1, self.frame + 1)
            elif k == "q":
                self.done = True
        else:
            if k == "n":
                self.ann["ball"].pop(self.frame, None)
                self._step(1)
            elif k == "f":
                self._step(5)
            elif k == "b":
                self._step(-1)
                self.ann["ball"].pop(self.frame, None)
            elif k == "q":
                self.done = True

    def _start_ball(self):
        if len(self.ann["pitch_points"]) < 4:
            print("Need at least 4 pitch points. Re-asking skipped points.")
            self.queue = [p for p in PROMPT_ORDER if p not in self.ann["pitch_points"]]
            return
        problem = self.check_pitch_points()
        if problem:
            print("PROBLEM with the pitch points:", problem, "Please click them again.")
            self.warning = problem
            self.ann["pitch_points"] = {}
            self.queue = list(PROMPT_ORDER)
            return
        self.warning = ""
        self.mode = "ball"
        self.frame = self._resume_frame()

    def _step(self, d: int):
        nxt = self.frame + d
        if nxt >= self.n_frames:
            print("Reached the last frame. Press q to save and quit.")
            nxt = self.n_frames - 1
        self.frame = max(0, nxt)


def _draw(img, lab: Labeller, mouse, scale):
    """Draw points, prompt and magnifier on a display copy of the frame."""
    vis = img.copy()
    for name, (x, y) in lab.ann["pitch_points"].items():
        cv2.drawMarker(vis, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    pts = [(int(x), int(y)) for f, (x, y) in sorted(lab.ann["ball"].items()) if f < lab.frame]
    for p in pts[-12:]:
        cv2.circle(vis, p, 4, (52, 104, 235), -1)

    disp = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else vis
    # Instruction bar, wrapped onto several lines so it fits narrow (vertical) videos
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    lines, cur = [], ""
    for word in lab.prompt().split():
        test = (cur + " " + word).strip()
        if cv2.getTextSize(test, font, fs, 1)[0][0] > disp.shape[1] - 20 and cur:
            lines.append(cur)
            cur = word
        else:
            cur = test
    lines.append(cur)
    bar = 12 + 22 * len(lines)
    _draw.bar_height = bar
    colour = (80, 80, 255) if lab.prompt().startswith("REDO") else (255, 255, 255)
    cv2.rectangle(disp, (0, 0), (disp.shape[1], bar), (20, 20, 20), -1)
    for i, line in enumerate(lines):
        cv2.putText(disp, line, (10, 23 + 22 * i), font, fs, colour, 1, cv2.LINE_AA)

    if mouse is not None:  # magnifier: 6x zoom of a 40x40 px patch, in the corner away from the mouse
        mx, my = int(mouse[0] / scale), int(mouse[1] / scale)
        r, z = 20, 6
        h, w = img.shape[:2]
        x0, y0 = np.clip(mx - r, 0, w - 2 * r), np.clip(my - r, 0, h - 2 * r)
        patch = cv2.resize(vis[y0:y0 + 2 * r, x0:x0 + 2 * r], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        cx, cy = (mx - x0) * z, (my - y0) * z
        cv2.line(patch, (cx, 0), (cx, patch.shape[0]), (0, 255, 0), 1)
        cv2.line(patch, (0, cy), (patch.shape[1], cy), (0, 255, 0), 1)
        ph, pw = patch.shape[:2]
        left = mouse[0] > disp.shape[1] / 2
        px = 10 if left else disp.shape[1] - pw - 10
        top = bar + 10
        if ph + top < disp.shape[0] and pw + 20 < disp.shape[1]:
            disp[top:top + ph, px:px + pw] = patch
            cv2.rectangle(disp, (px, top), (px + pw, top + ph), (255, 255, 255), 1)
    return disp


def run(clip_path: str, out_path: str | None, max_width: int = 1600, max_height: int = 900):
    clip_path = Path(clip_path)
    out_path = Path(out_path) if out_path else Path("data/annotations") / f"{clip_path.stem}.json"

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise IOError(f"Could not open {clip_path}")
    frames = []
    while True:  # clips are only a few seconds, so keeping them in memory is fine
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not frames:
        raise IOError("No frames read from the clip.")
    h, w = frames[0].shape[:2]

    if out_path.exists():
        ann = load_annotation(out_path)
        print(f"Resuming {out_path}: {len(ann['pitch_points'])} pitch points, {len(ann['ball'])} ball points")
    else:
        ann = {"clip_id": clip_path.stem, "video": clip_path.name, "fps": fps,
               "frame_size": [w, h], "pitch_frame": 0, "pitch_points": {}, "ball": {}}

    lab = Labeller(len(frames), ann)
    scale = min(1.0, max_width / w, max_height / h)  # fit laptop/projector screens
    state = {"mouse": None}

    def on_mouse(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and y > getattr(_draw, "bar_height", 34):  # ignore clicks on the prompt bar
            lab.click(x / scale, y / scale)
            save_annotation(ann, out_path)

    win = "Cricket click tool"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    print(__doc__)
    while not lab.done:
        cv2.imshow(win, _draw(frames[lab.frame], lab, state["mouse"], scale))
        k = cv2.waitKey(20) & 0xFF
        if k == 255:
            continue
        if k == 27:  # Esc behaves like q
            k = ord("q")
        lab.key(chr(k))
        save_annotation(ann, out_path)
    cv2.destroyAllWindows()
    save_annotation(ann, out_path)
    print(f"Saved {out_path}: {len(ann['pitch_points'])} pitch points, {len(ann['ball'])} ball points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Click pitch points and the ball, frame by frame.")
    ap.add_argument("--clip", required=True, help="trimmed delivery clip (.mp4)")
    ap.add_argument("--out", default=None, help="output JSON (default data/annotations/<clip>.json)")
    ap.add_argument("--max-width", type=int, default=1600, help="shrink the window if your screen is small")
    ap.add_argument("--max-height", type=int, default=900, help="shrink the window if your screen is short")
    a = ap.parse_args()
    run(a.clip, a.out, a.max_width, a.max_height)
