"""
src/bounce.py
-------------
Bounce-point feasibility module for Cricket Delivery Analytics.

Given ball positions in a broadcast clip (one pixel point per frame, from manual
clicking or from YOLO) and 4+ known pitch markings clicked on one frame, this
module:

1. Finds the frame where the ball bounces (a sharp change in the ball's path).
2. Estimates the bounce position *between* frames by intersecting two line fits.
3. Maps that pixel point onto a top-down pitch with a homography.
4. Reports the distance from the batter's stumps (and a length class, once the
   team has chosen thresholds).

Why a homography works here (the core argument for the proposal):
A single camera cannot normally tell how high the ball is. But at the bounce the
ball is ON the ground, and a homography maps ground-plane points exactly.
So the bounce is the one moment a single camera can locate the ball on the pitch.

Coordinate system for the top-down pitch (metres):
- Origin (0, 0) = base of the batter's middle stump (the FAR end in an end-on view
  from behind the bowler).
- y = distance along the pitch towards the bowler. Bowler's stumps are at y = 20.12.
- x = sideways, positive = to the RIGHT as seen on screen from the bowler's-end camera.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Pitch geometry
# ---------------------------------------------------------------------------
# Values below are from the MCC Laws of Cricket (Laws 6, 7 and 8) as we
# understand them. TODO(team): confirm each against https://www.lords.org/mcc/the-laws
# before quoting them in the report.
PITCH_LENGTH = 20.12        # stumps to stumps (22 yards)
PITCH_WIDTH = 3.05          # 10 ft
POPPING_OFFSET = 1.22       # popping crease is 4 ft in front of the stumps
RETURN_OFFSET = 1.32        # return creases are 4 ft 4 in either side of middle stump line
STUMPS_HALF_WIDTH = 0.1143  # 9 in wide set of stumps
WIDE_OFFSET = 0.89          # wide guidelines (limited-overs): 35 in either side of middle stump line.
                            # TODO(team): confirm in the ICC playing conditions. Our clip_001
                            # calibration measured them at +/-0.88-0.90 m, which agrees.

# Named reference points you can click. "left"/"right" = as seen ON SCREEN.
# Best choice: the 4 corners where the popping crease meets the return creases
# (2 at each end). Those are usually the clearest white lines on TV.
PITCH_POINTS = {
    "far_popping_left":     (-RETURN_OFFSET, POPPING_OFFSET),
    "far_popping_right":    (RETURN_OFFSET, POPPING_OFFSET),
    "near_popping_left":    (-RETURN_OFFSET, PITCH_LENGTH - POPPING_OFFSET),
    "near_popping_right":   (RETURN_OFFSET, PITCH_LENGTH - POPPING_OFFSET),
    "far_bowling_left":     (-RETURN_OFFSET, 0.0),
    "far_bowling_right":    (RETURN_OFFSET, 0.0),
    "near_bowling_left":    (-RETURN_OFFSET, PITCH_LENGTH),
    "near_bowling_right":   (RETURN_OFFSET, PITCH_LENGTH),
    # Inner "wide guideline" lines on the popping crease: use when the outer lines are cut off
    "far_wide_left":        (-WIDE_OFFSET, POPPING_OFFSET),
    "far_wide_right":       (WIDE_OFFSET, POPPING_OFFSET),
    "near_wide_left":       (-WIDE_OFFSET, PITCH_LENGTH - POPPING_OFFSET),
    "near_wide_right":      (WIDE_OFFSET, PITCH_LENGTH - POPPING_OFFSET),
    "far_middle_stump_base":  (0.0, 0.0),
    "near_middle_stump_base": (0.0, PITCH_LENGTH),
}
# "far" = batter's end (top of the screen), "near" = bowler's end (bottom).

# Length classes, in metres from the base of the batter's stumps.
# There is no official standard for these zones. Defaults follow the zones in:
#   "Does 'Good Length Outside Off' Really Work? A Ball-Tracking Study of Wickets in the IPL",
#   NHSJS (2026), https://nhsjs.com/?p=45883 : yorker 0-3, full 3-5.5, good length 5.5-7.5,
#   short 7.5-10, bouncer 10+ (they call the cutoffs approximate). We merge short + bouncer
#   into one "short" class to keep our 4 classes. Meaning: distance < 3.0 -> yorker, etc.
LENGTH_THRESHOLDS = [("yorker", 3.0), ("full", 5.5), ("good length", 7.5), ("short", 99.0)]
LENGTH_SOURCE = "Zones after NHSJS (2026) IPL ball-tracking study; short + bouncer merged"

# Chart colours (blue = before bounce, orange = after bounce / bounce point)
C_PRE, C_POST, C_TRUE = "#2a78d6", "#eb6834", "#1baf7a"
C_TEXT, C_MUTED, C_SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
C_GRID, C_SPINE, C_HOLLOW = "#e6e5e0", "#b5b4ae", "#5C6B63"   # the dashboard swaps these in dark mode
ZONE_TEXT = None   # zone label colours on the chart background; None = same as ZONE_HEX


# ---------------------------------------------------------------------------
# Annotation files (one small JSON per clip, safe to commit to GitHub)
# ---------------------------------------------------------------------------
def load_annotation(path) -> dict:
    """Load a clip annotation JSON written by click_tool.py (or synthetic.py)."""
    with open(path) as f:
        ann = json.load(f)
    # JSON keys are strings; convert frame numbers back to ints
    ann["ball"] = {int(k): tuple(v) for k, v in ann.get("ball", {}).items()}
    ann["pitch_points"] = {k: tuple(v) for k, v in ann.get("pitch_points", {}).items()}
    return ann


def save_annotation(ann: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = dict(ann)
    out["ball"] = {str(k): [float(v[0]), float(v[1])] for k, v in sorted(ann["ball"].items())}
    out["pitch_points"] = {k: [float(v[0]), float(v[1])] for k, v in ann["pitch_points"].items()}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


# ---------------------------------------------------------------------------
# Homography
# ---------------------------------------------------------------------------
def compute_homography(pitch_points: dict) -> tuple[np.ndarray, float]:
    """
    Build the image -> pitch homography from clicked reference points.

    Args:
        pitch_points: {name: (pixel_x, pixel_y)} with names from PITCH_POINTS.
    Returns:
        (H, error_m): 3x3 matrix, and the mean error in metres when the clicked
        points are mapped back onto the pitch. With exactly 4 points the error is
        always ~0 (4 points fit perfectly), so click 5-6 if you can to get a
        real accuracy check.
    """
    names = [n for n in pitch_points if n in PITCH_POINTS]
    if len(names) < 4:
        raise ValueError(f"Need at least 4 known pitch points, got {len(names)}: {names}")
    img = np.array([pitch_points[n] for n in names], dtype=np.float64)
    world = np.array([PITCH_POINTS[n] for n in names], dtype=np.float64)
    H, _ = cv2.findHomography(img, world, method=0)
    if H is None:
        raise ValueError("Homography failed. Are 3 or more of the points on one straight line?")
    err = np.linalg.norm(image_to_pitch(H, img) - world, axis=1).mean()
    return H, float(err)


def image_to_pitch(H: np.ndarray, pts) -> np.ndarray:
    """Map pixel points (N,2) to pitch metres (N,2)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def pitch_to_image(H: np.ndarray, pts) -> np.ndarray:
    """Map pitch metres (N,2) back to pixels (N,2). Used for drawing."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Bounce detection
# ---------------------------------------------------------------------------
def _fit(t, v, deg):
    """Polynomial fit; returns (coefficients, sum of squared residuals)."""
    c = np.polyfit(t, v, deg)
    r = v - np.polyval(c, t)
    return c, float(np.sum(r ** 2))


def trim_after_contact(ball: dict, min_dx: float = 8.0) -> dict:
    """
    Drop the positions after the bat (or pad) hits the ball.

    Until it reaches the batter, a delivery keeps moving the same way sideways on
    screen (the bounce changes its up/down direction, not its sideways direction).
    A shot sends it back the other way. So we cut at the first clear, sustained
    reversal of the sideways motion (two steps of at least `min_dx` pixels).
    """
    fs = sorted(ball)
    if len(fs) < 6:
        return ball
    dx = [ball[b][0] - ball[a][0] for a, b in zip(fs, fs[1:])]
    main = np.sign(np.median(dx[:max(3, len(dx) // 3)]))
    if main == 0:
        return ball
    for i in range(3, len(dx) - 1):
        if (np.sign(dx[i]) == -main and abs(dx[i]) >= min_dx
                and np.sign(dx[i + 1]) == -main and abs(dx[i + 1]) >= min_dx):
            return {f: ball[f] for f in fs[:i + 1]}
    return ball


def flight_only(ball: dict, max_gap: int = 2) -> dict:
    """
    Keep only the ball's continuous flight from release to the batter.

    An automatic track can include the ball in the bowler's hand during the run-up.
    That part is separated from the delivery by a gap in frames or a sudden jump, so we
    split the track at gaps longer than `max_gap` frames or jumps much bigger than the
    ball's normal step, and keep the LONGEST piece (the delivery).
    """
    fs = sorted(ball)
    if len(fs) < 6:
        return ball
    steps = [np.hypot(ball[b][0] - ball[a][0], ball[b][1] - ball[a][1]) / (b - a) for a, b in zip(fs, fs[1:])]
    typical = float(np.median(steps))
    pieces, cur = [], [fs[0]]
    for (a, b), st in zip(zip(fs, fs[1:]), steps):
        if (b - a) > max_gap or st > max(60.0, 3.5 * typical):
            pieces.append(cur)
            cur = [b]
        else:
            cur.append(b)
    pieces.append(cur)
    # the delivery is the longest continuous piece (ties: the later one); shorter pieces are the
    # ball in the hand, or whatever the tracker latched onto after the ball left the picture
    keep = max(reversed(pieces), key=len)
    return {f: ball[f] for f in keep}


def delivery_flight(ball: dict) -> dict:
    """
    The ball's flight from release to the batter: first drop the run-up (the ball in the
    bowler's hand moves much faster on screen than in flight, so flight_only splits there),
    then cut at the bat (trim_after_contact). The other order fails: the arm swing before
    release can look like the sideways reversal that marks the bat.
    """
    return _drop_release(trim_after_contact(flight_only(ball)))


def _drop_release(ball: dict, max_drop: int = 2, min_step: float = 3.0) -> dict:
    """
    Drop the last point or two in the bowler's hand: at release the path turns sharply
    (the hand swings up and over, the ball heads down the pitch). A bounce can't happen
    that early, so a sharp turn in the first steps is the release, not a bounce.
    """
    fs = sorted(ball)
    for _ in range(max_drop):
        if len(fs) < 8:
            break
        a, b, c = (np.array(ball[f], dtype=float) for f in fs[:3])
        v1, v2 = b - a, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < min_step or n2 < min_step or np.dot(v1, v2) / (n1 * n2) > 0.5:  # turn under 60 degrees
            break
        fs = fs[1:]
    return {f: ball[f] for f in fs}


def detect_bounce(ball: dict, min_before: int = 4, min_after: int = 2, local_window: int = 4) -> dict:
    """
    Find the bounce in a ball track.

    Idea: plot the ball's vertical pixel position (y) against frame number.
    Before and after the bounce the path is smooth; AT the bounce it has a sharp
    corner. We try every possible split point, fit a smooth curve on each side,
    and keep the split where the two curves fit best (a "change point").
    The post-bounce side must head UP the screen faster than before (the ball
    rebounding off the pitch), which rules out false corners.

    Then, to locate the bounce between two frames, we fit straight lines to the
    few points right before and right after the split and intersect them.

    Args:
        ball: {frame_index: (x, y)} pixel positions; missing frames are fine.
        min_before: minimum tracked points needed before the bounce.
        min_after: minimum tracked points needed after the bounce (kept low because
            a yorker may only have 2-3 frames before it reaches the bat/stumps).
        local_window: points on each side used for the final line intersection.
    Returns:
        dict with bounce_frame (fractional), bounce_px (x, y), and diagnostics.
    """
    ball = delivery_flight(ball)
    frames = np.array(sorted(ball), dtype=np.float64)
    if len(frames) < min_before + min_after:
        raise ValueError(f"Need at least {min_before + min_after} tracked points, got {len(frames)}")
    xs = np.array([ball[int(f)][0] for f in frames])
    ys = np.array([ball[int(f)][1] for f in frames])

    best = None
    for i in range(min_before - 1, len(frames) - min_after):
        pre, post = slice(0, i + 1), slice(i + 1, None)
        # Gentle curves for the search: the path bends a little (gravity + perspective).
        # Very short sides get a straight line instead.
        _, sse_pre = _fit(frames[pre], ys[pre], 2 if i + 1 >= 4 else 1)
        n_post = len(frames) - i - 1
        _, sse_post = _fit(frames[post], ys[post], 2 if n_post >= 4 else 1)
        # Local straight lines either side of the split
        lp = slice(max(0, i + 1 - local_window), i + 1)
        lq = slice(i + 1, i + 1 + local_window)
        (a1, b1), _ = _fit(frames[lp], ys[lp], 1)
        (a2, b2), _ = _fit(frames[lq], ys[lq], 1)
        # Rebound check: after the bounce y must decrease (move up) faster than before
        if a2 >= a1:
            continue
        cost = sse_pre + sse_post
        if best is None or cost < best["cost"]:
            best = dict(i=i, cost=cost, a1=a1, b1=b1, a2=a2, b2=b2, lp=lp, lq=lq)

    if best is None:
        raise ValueError("No bounce found: the track never turns upward. Check the clicks.")

    i, lp, lq = best["i"], best["lp"], best["lq"]
    t_b = (best["b2"] - best["b1"]) / (best["a1"] - best["a2"])
    # Keep the intersection between the two frames that bracket the split
    t_b = float(np.clip(t_b, frames[i] - 1.0, frames[i + 1] + 1.0))
    y_b = float(best["a1"] * t_b + best["b1"])
    # x position: average of the pre and post straight lines at t_b
    cx1, _ = _fit(frames[lp], xs[lp], 1)
    cx2, _ = _fit(frames[lq], xs[lq], 1)
    x_b = float((np.polyval(cx1, t_b) + np.polyval(cx2, t_b)) / 2)

    n = len(frames)
    rms = float(np.sqrt(best["cost"] / n))
    return {
        "bounce_frame": t_b,
        "bounce_px": (x_b, y_b),
        "last_frame_before": int(frames[i]),
        "first_frame_after": int(frames[i + 1]),
        "slope_before_px_per_frame": float(best["a1"]),
        "slope_after_px_per_frame": float(best["a2"]),
        "fit_rms_px": rms,
        "n_points": n,
        "fits": {
            "pre_y": (float(best["a1"]), float(best["b1"])),
            "post_y": (float(best["a2"]), float(best["b2"])),
            "pre_frames": frames[lp].tolist(),
            "post_frames": frames[lq].tolist(),
        },
    }


def classify_length(distance_m: float, thresholds=None):
    """Length class for a bounce distance (metres from the batter's stumps)."""
    thresholds = thresholds if thresholds is not None else LENGTH_THRESHOLDS
    if thresholds is None:
        return None
    if distance_m < -0.5:
        return "behind stumps (check calibration)"
    for name, limit in thresholds:
        if distance_m < limit:
            return name
    return thresholds[-1][0]


BALL_RADIUS_M = 0.036  # a cricket ball is about 72 mm across (assumption: check Law 4)


def ground_contact_px(H: np.ndarray, centre_px) -> tuple:
    """
    Correct the clicked ball CENTRE to the point where the ball TOUCHES the ground.

    At the bounce the ball's centre is one radius (~3.6 cm) above the pitch. From a
    camera low behind the bowler, that small height looks like extra distance down the
    pitch (about 0.3 m in our simulation). The contact point is roughly one ball-radius
    BELOW the centre on screen. We get the radius in pixels from the homography: the
    pixels-per-metre sideways at the bounce spot times 0.036 m.
    """
    cx, cy = centre_px
    gx, gy = image_to_pitch(H, [centre_px])[0]
    for _ in range(3):  # a few small refinement steps
        side = pitch_to_image(H, [[gx - 0.5, gy], [gx + 0.5, gy]])
        r_px = BALL_RADIUS_M * np.linalg.norm(side[1] - side[0])  # per 1.0 m
        gx, gy = image_to_pitch(H, [(cx, cy + r_px)])[0]
    return (float(cx), float(cy + r_px)), float(r_px)


class FullToss(ValueError):
    """The ball reached the batter without bouncing."""


def no_bounce_seen(ball: dict, H: np.ndarray) -> dict:
    """
    No bounce before the bat. Two cases, told apart by where the last flight points
    land when projected onto the pitch:
    - Yorker: the ball is coming DOWN at the batter's feet (projections move back toward
      the bowler as it drops) and the last point projects within the yorker zone. The bounce
      is hidden by the bat or feet; we estimate it at the last point (slightly too close to
      the stumps, since the ball is still a little above the ground).
    - Full toss: the projections run past the stumps (the ball is high in the air).
    """
    fl = delivery_flight(ball)
    fs = sorted(fl)
    if len(fs) < 4:
        raise ValueError(f"Need at least 4 tracked points, got {len(fs)}")
    proj = image_to_pitch(H, [fl[f] for f in fs])
    d = proj[:, 1]
    yorker_zone = LENGTH_THRESHOLDS[0][1]
    if d[-1] < -0.5 or d[-1] < d[-3] - 0.3:
        raise FullToss("Full toss: the ball reached the batter without bouncing.")
    if not (0.0 <= d[-1] <= yorker_zone and d[-1] >= d[-3] - 0.05):
        raise ValueError("No bounce found: the track never turns upward. Check the clicks.")
    f_last = fs[-1]
    return {"bounce_frame": float(f_last), "bounce_px": tuple(fl[f_last]), "last_frame_before": int(f_last),
            "first_frame_after": int(f_last), "estimated": True, "n_points": len(fs),
            "note": "No bounce seen before the bat: the ball came down at the batter's feet. "
                    "Length estimated from where it was last seen (a yorker)."}


def analyse_clip(ann: dict, radius_correction: bool = True) -> dict:
    """Full pipeline for one annotated clip: bounce -> pitch position -> length."""
    H, h_err = compute_homography(ann["pitch_points"])
    try:
        bounce = detect_bounce(ann["ball"])
    except ValueError as e:
        if "No bounce found" not in str(e):
            raise
        bounce = no_bounce_seen(ann["ball"], H)
        radius_correction = False
    contact_px, r_px = bounce["bounce_px"], 0.0
    if radius_correction:
        contact_px, r_px = ground_contact_px(H, bounce["bounce_px"])
    bounce["contact_px"] = contact_px
    bounce["ball_radius_px"] = r_px
    bx, by = image_to_pitch(H, [contact_px])[0]
    result = {
        "clip_id": ann.get("clip_id", "?"),
        "fps": ann.get("fps"),
        **bounce,
        "H": H,
        "homography_error_m": h_err,
        "bounce_pitch_m": (float(bx), float(by)),
        "distance_from_stumps_m": float(by),
        "line_offset_m": float(bx),
        "length_class": classify_length(float(by)),
    }
    if ann.get("true_bounce_m") is not None:
        tx, ty = ann["true_bounce_m"]
        result["error_vs_truth_m"] = float(np.hypot(bx - tx, by - ty))
    return result


# ---------------------------------------------------------------------------
# Figures for the report / presentation
# ---------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(C_SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_SPINE)
    ax.tick_params(colors=C_MUTED, labelsize=9)
    ax.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_trajectory(ann: dict, res: dict, out_path=None, figsize=(8, 4.5)):
    """Vertical pixel position vs frame, with the two fits and the bounce marked.
    Points not used for the bounce (ball in the hand, after the bat) are drawn in grey."""
    used = set(delivery_flight(ann["ball"]))
    all_frames = np.array(sorted(ann["ball"]))
    ignored = np.array([f for f in all_frames if f not in used])
    frames = np.array(sorted(used))
    ys = np.array([ann["ball"][f][1] for f in frames])
    pre = frames <= res["last_frame_before"]

    fig, ax = plt.subplots(figsize=figsize, facecolor=C_SURFACE)
    _style(ax)
    if len(ignored):
        ax.plot(ignored, [ann["ball"][f][1] for f in ignored], "o", color="#c4c9c5", ms=6,
                mec=C_SURFACE, mew=1, label="Not used (hand / after bat)")
    ax.plot(frames[pre], ys[pre], "o", color=C_PRE, ms=7, mec=C_SURFACE, mew=1.5, label="Before bounce")
    ax.plot(frames[~pre], ys[~pre], "o", color=C_POST, ms=7, mec=C_SURFACE, mew=1.5, label="After bounce")

    tb = res["bounce_frame"]
    if "fits" in res:
        a1, b1 = res["fits"]["pre_y"]
        a2, b2 = res["fits"]["post_y"]
        t1 = np.array([res["fits"]["pre_frames"][0], tb])
        t2 = np.array([tb, res["fits"]["post_frames"][-1]])
        ax.plot(t1, a1 * t1 + b1, color=C_PRE, lw=2)
        ax.plot(t2, a2 * t2 + b2, color=C_POST, lw=2)
    ax.plot([tb], [res["bounce_px"][1]], marker="X", color=C_TEXT, ms=12, mec=C_SURFACE, mew=1.5)
    label = "Hidden bounce (estimated)" if res.get("estimated") else f"Bounce ≈ frame {tb:.1f}"
    ax.annotate(label, (tb, res["bounce_px"][1]),
                xytext=(-12, -20), textcoords="offset points", ha="right", color=C_TEXT, fontsize=10)

    ax.invert_yaxis()  # so "up the screen" is up on the chart
    ax.set_xlabel("Frame", color=C_MUTED)
    ax.set_ylabel("Ball height on screen (pixel y, up = higher)", color=C_MUTED)
    ax.set_title(f"{res['clip_id']}: ball path on screen", color=C_TEXT, loc="left", fontsize=12)
    ax.legend(frameon=False, labelcolor=C_TEXT, fontsize=9)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, facecolor=C_SURFACE)
    return fig


def draw_pitch(ax):
    """Top-down pitch, oriented like the camera view: batter's end at the TOP."""
    ax.set_facecolor("#d9cfae")
    hw = PITCH_WIDTH / 2
    line = dict(color="white", lw=2)
    for y0, sign in ((0.0, 1), (PITCH_LENGTH, -1)):
        ax.plot([-RETURN_OFFSET, RETURN_OFFSET], [y0, y0], **line)                      # bowling crease
        yp = y0 + sign * POPPING_OFFSET
        ax.plot([-hw, hw], [yp, yp], **line)                                              # popping crease
        for xr in (-RETURN_OFFSET, RETURN_OFFSET):
            ax.plot([xr, xr], [y0 - sign * 0.6, yp], **line)                             # return creases
        ax.plot([-STUMPS_HALF_WIDTH, STUMPS_HALF_WIDTH], [y0, y0], color="#3b2f1e", lw=5)  # stumps
    ax.set_xlim(-hw - 0.2, hw + 0.2)
    ax.set_ylim(PITCH_LENGTH + 1.5, -1.5)  # 0 m (batter) at the top, like the broadcast view
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks(range(0, 21, 2))
    ax.set_ylabel("Metres from batter's stumps", color=C_MUTED)
    ax.tick_params(colors=C_MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)


ZONE_SHADES = ["#efe7cf", "#e4d8b4", "#efe7cf", "#e4d8b4"]


def plot_pitch_map(results: list, out_path=None, truth=None, thresholds=None, highlight=None,
                   figsize=(3.8, 9)):
    """
    Bounce points of one or more deliveries on a top-down pitch, with the length zones.
    results: list of dicts with 'clip_id' and 'bounce_pitch_m'. highlight: clip_id to emphasise.
    """
    thresholds = thresholds if thresholds is not None else LENGTH_THRESHOLDS
    fig, ax = plt.subplots(figsize=figsize, facecolor=C_SURFACE)
    draw_pitch(ax)
    if thresholds:
        lo = 0.0
        hw = PITCH_WIDTH / 2
        for i, (name, hi) in enumerate(thresholds):
            end = PITCH_LENGTH - POPPING_OFFSET
            top = min(hi, end)
            ax.axhspan(lo, top, xmin=0.04, xmax=0.96, color=ZONE_SHADES[i % 4], zorder=0.5)
            if top < end:
                ax.axhline(top, color="#b9ab84", lw=1, ls="--", zorder=0.6)
            ax.text(-hw + 0.05, (lo + min(top, lo + 3)) / 2, name, fontsize=8, color=C_MUTED,
                    va="center", zorder=3)
            lo = top
            if top >= end:
                break
    for r in results:
        bx, by = r["bounce_pitch_m"]
        big = highlight is None or r.get("clip_id") == highlight
        ax.plot(bx, by, "o", color=C_POST if big else "#c9a58c", ms=12 if big else 8,
                mec="white", mew=2, zorder=5)
        ax.annotate(f"{r.get('clip_id', '')}\n{by:.1f} m", (bx, by), xytext=(10, -4),
                    textcoords="offset points", fontsize=8, color=C_TEXT, zorder=6)
    if truth:
        for tx, ty in truth:
            ax.plot(tx, ty, "D", color=C_TRUE, ms=8, mec="white", mew=1.5, zorder=4)
    ax.set_title("Bounce points (top-down)", color=C_TEXT, fontsize=11, loc="left")
    if truth:
        handles = [plt.Line2D([], [], marker="o", ls="", color=C_POST, mec="white", ms=9, label="Estimated"),
                   plt.Line2D([], [], marker="D", ls="", color=C_TRUE, mec="white", ms=7, label="True")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2,
                  frameon=False, fontsize=8, labelcolor=C_TEXT)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, facecolor=C_SURFACE)
    return fig


def plot_pitch_zoom(results: list, highlight=None, thresholds=None, max_m: float = 12.0, figsize=(3.6, 6.4)):
    """
    The batter's half of the pitch seen from above (0 to max_m metres from the stumps), with the
    length zones in their colours. Other deliveries are small hollow dots; `highlight` is the big one.
    """
    thresholds = thresholds or LENGTH_THRESHOLDS
    fig, ax = plt.subplots(figsize=figsize, facecolor=C_SURFACE)
    hw = PITCH_WIDTH / 2
    ax.set_facecolor(C_SURFACE)
    ax.add_patch(plt.Rectangle((-hw, -0.6), PITCH_WIDTH, max_m + 0.6, color="#E4D8B8", zorder=0))
    lo = 0.0
    for name, hi in thresholds:
        top = min(hi, max_m)
        ax.add_patch(plt.Rectangle((-hw, lo), PITCH_WIDTH, top - lo, color=ZONE_HEX.get(name, "#cccccc"),
                                   alpha=0.20, lw=0, zorder=1))
        ax.text(-hw - 0.12, (lo + top) / 2, name, ha="right", va="center", fontsize=8.5,
                color=(ZONE_TEXT or ZONE_HEX).get(name, C_MUTED), fontweight="bold")
        if top < max_m:
            ax.plot([-hw, hw], [top, top], color="white", lw=1, ls=(0, (3, 2)), zorder=2)
        lo = top
        if top >= max_m:
            break
    line = dict(color="white", lw=2, zorder=3)
    ax.plot([-hw, hw], [POPPING_OFFSET] * 2, **line)
    ax.plot([-RETURN_OFFSET, RETURN_OFFSET], [0, 0], **line)
    for xr in (-RETURN_OFFSET, RETURN_OFFSET):
        ax.plot([xr, xr], [-0.6, POPPING_OFFSET], **line)
    ax.plot([-STUMPS_HALF_WIDTH, STUMPS_HALF_WIDTH], [0, 0], color="#3b2f1e", lw=6, zorder=4, solid_capstyle="butt")
    for r in results:
        bx, by = r["bounce_pitch_m"]
        if by > max_m + 0.5 or by < -1:
            continue
        cur = highlight is not None and r.get("clip_id") == highlight
        if highlight is None:   # overview: every ball filled in its zone colour
            cls = classify_length(by, thresholds)
            ax.plot(bx, by, "o", ms=10, color=ZONE_HEX.get(cls, "#777"), mec="white", mew=1.8, zorder=7)
        elif cur:
            ax.plot(bx, by, "o", ms=15, color="#B3261E", mec="white", mew=2.5, zorder=8)
            ax.annotate(f"{by:.1f} m", (bx, by), xytext=(13, -4), textcoords="offset points", fontsize=10,
                        fontweight="bold", color="#17201B", zorder=9)   # on the pitch: dark in both modes
        else:
            ax.plot(bx, by, "o", ms=8, mfc="none", mec=C_HOLLOW, mew=1.6, zorder=6)
    ax.set_xlim(-hw - 1.25, hw + 0.2)
    ax.set_ylim(max_m, -0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks(range(0, int(max_m) + 1, 2))
    ax.yaxis.tick_right()
    ax.tick_params(colors=C_MUTED, labelsize=8, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(hw + 0.6, max_m + 0.15, "m from stumps", ha="right", va="top", fontsize=7.5, color=C_MUTED)
    fig.tight_layout(pad=0.4)
    return fig


def plot_length_mix(classes: list, thresholds=None, figsize=(4.2, 2.4)):
    """How many deliveries fell in each length zone: horizontal bars in the zone colours,
    each labelled with its count (the zone names make the colours readable for everyone)."""
    thresholds = thresholds or LENGTH_THRESHOLDS
    names = [n for n, _ in thresholds]
    counts = [sum(1 for c in classes if c == n) for n in names]
    fig, ax = plt.subplots(figsize=figsize, facecolor=C_SURFACE)
    ax.set_facecolor(C_SURFACE)
    y = np.arange(len(names))[::-1]
    ax.barh(y, counts, height=0.62, color=[ZONE_HEX.get(n, "#999") for n in names], edgecolor=C_SURFACE, lw=2)
    for yi, c in zip(y, counts):
        ax.text(c + max(counts + [1]) * 0.03, yi, str(c), va="center", fontsize=9, color=C_TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=C_TEXT)
    ax.set_xlim(0, max(counts + [1]) * 1.18)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.4)
    return fig


# Overlay colours (BGR), matching the dashboard: chalk white, ball red, clay, pitch green
OV_WHITE, OV_RED, OV_CLAY, OV_GREEN, OV_INK = (243, 247, 246), (30, 38, 179), (138, 180, 200), (46, 59, 15), (29, 36, 21)
# One colour per length zone, shared by the video, the pitch maps and the dashboard
ZONE_HEX = {"yorker": "#9C3D54", "full": "#C27618", "good length": "#3E8A57", "short": "#2F64B3"}
ZONE_BGR = {k: tuple(int(v[i:i + 2], 16) for i in (5, 3, 1)) for k, v in ZONE_HEX.items()}


def _blend(frame, overlay, alpha):
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)


def _smooth_path(pts: dict, t0, t1, end_px=None, start_px=None, n=40):
    """Smooth curve through tracked points between frames t0 and t1 (quadratic fit per axis),
    pinned to start_px / end_px (the bounce point) where given. Returns (times, xy) arrays."""
    fs = np.array(sorted(f for f in pts if t0 - 1e-6 <= f <= t1 + 1e-6), dtype=float)
    if len(fs) == 0:
        return np.zeros(0), np.zeros((0, 2))
    xy = np.array([pts[int(f)] for f in fs], dtype=float)
    if start_px is not None:
        fs, xy = np.r_[t0, fs], np.vstack([start_px, xy])
    if end_px is not None:
        fs, xy = np.r_[fs, t1], np.vstack([xy, end_px])
    deg = 2 if len(fs) >= 4 else 1
    tt = np.linspace(fs[0], fs[-1], n)
    if len(fs) < 2:
        return tt[:1], xy[:1]
    w = np.ones(len(fs))
    if start_px is not None:
        w[0] = 20.0          # make the curve pass through the bounce point
    if end_px is not None:
        w[-1] = 20.0
    cx = np.polyfit(fs, xy[:, 0], deg, w=w)
    cy = np.polyfit(fs, xy[:, 1], deg, w=w)
    return tt, np.c_[np.polyval(cx, tt), np.polyval(cy, tt)]


def _tube(frame, xy, colour, width, alpha=0.85):
    """A soft ball-tracking 'tube': dark shadow, coloured body, light core."""
    if len(xy) < 2:
        return
    pts = np.round(xy).astype(np.int32).reshape(-1, 1, 2)
    ov = frame.copy()
    cv2.polylines(ov, [pts + 1], False, (20, 20, 20), width + 4, cv2.LINE_AA)
    cv2.polylines(ov, [pts], False, colour, width + 1, cv2.LINE_AA)
    _blend(frame, ov, alpha)
    cv2.polylines(frame, [pts], False, (255, 255, 255), max(1, width // 3), cv2.LINE_AA)


def _pitch_poly(H, corners_m):
    return np.round(pitch_to_image(H, corners_m)).astype(np.int32)


def _label_card(frame, title, sub, chip_colour, scale):
    """Top-left result card: big distance, small length chip underneath."""
    f = cv2.FONT_HERSHEY_DUPLEX
    s1, s2 = 0.95 * scale, 0.55 * scale
    t1 = max(1, int(round(2 * scale)))
    (w1, h1), _ = cv2.getTextSize(title, f, s1, t1)
    (w2, h2), _ = cv2.getTextSize(sub, f, s2, max(1, t1 - 1))
    pad = int(12 * scale)
    w = max(w1, w2 + 2 * pad) + 2 * pad
    h = h1 + h2 + 4 * pad
    x0, y0 = int(14 * scale), int(14 * scale)
    ov = frame.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), OV_GREEN, -1)
    _blend(frame, ov, 0.88)
    cv2.rectangle(frame, (x0, y0), (x0 + int(5 * scale), y0 + h), OV_RED, -1)
    cv2.putText(frame, title, (x0 + pad + int(4 * scale), y0 + pad + h1), f, s1, (255, 255, 255), t1, cv2.LINE_AA)
    cy0 = y0 + 2 * pad + h1
    cv2.rectangle(frame, (x0 + pad + int(4 * scale), cy0), (x0 + 3 * pad + w2 + int(4 * scale), cy0 + h2 + pad),
                  chip_colour, -1)
    cv2.putText(frame, sub, (x0 + 2 * pad + int(4 * scale), cy0 + h2 + pad // 2), f, s2, OV_INK,
                max(1, t1 - 1), cv2.LINE_AA)


def _inset(res, thresholds, size_h, scale):
    """Small top-down pitch with length zones and the bounce point."""
    thresholds = thresholds or LENGTH_THRESHOLDS
    pad = 0.35
    ppm = size_h / (PITCH_LENGTH + 2 * 1.2)
    iw = int((PITCH_WIDTH + 2 * pad) * ppm)
    img = np.full((int(size_h), iw, 3), (88, 150, 178), np.uint8)           # pitch colour
    to = lambda x, y: (int((x + PITCH_WIDTH / 2 + pad) * ppm), int((y + 1.2) * ppm))
    lo = 0.0
    end = PITCH_LENGTH - POPPING_OFFSET
    for name, hi in thresholds:
        top = min(hi, end)
        band = img.copy()
        cv2.rectangle(band, to(-PITCH_WIDTH / 2, lo), to(PITCH_WIDTH / 2, top), ZONE_BGR.get(name, OV_CLAY), -1)
        _blend(img, band, 0.22 if name != res.get("length_class") else 0.5)
        lo = top
        if top >= end:
            break
    for y0, sign in ((0.0, 1), (PITCH_LENGTH, -1)):
        yp = y0 + sign * POPPING_OFFSET
        cv2.line(img, to(-PITCH_WIDTH / 2, yp), to(PITCH_WIDTH / 2, yp), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(img, to(-STUMPS_HALF_WIDTH, y0), to(STUMPS_HALF_WIDTH, y0), (30, 47, 59), max(2, int(3 * scale)))
    mx, my = res["bounce_pitch_m"]
    r = max(3, int(5 * scale))
    cv2.circle(img, to(mx, my), r + 1, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, to(mx, my), r, OV_RED, -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 255, 255), 1)
    return img


def write_annotated_video(clip_path, ann: dict, res: dict, out_path, thresholds=None,
                          show_calibration: bool = False, show_zones: bool = True, G: dict = None) -> str:
    """
    Copy of the clip with TV-style ball tracking:
    - the ball's flight only (no run-up, nothing after the bat) as a smooth tube:
      white before the bounce, red after it;
    - a flat pitch mark where it bounced, drawn on the pitch with the homography;
    - after the bounce, the length zones painted on the pitch (the one it hit stands out);
    - a result card (distance + length) and a small top-down pitch.
    show_calibration: also mark the crease points used for the homography.
    G: camera path ({frame: matrix onto frame 0}) when the camera zoomed/panned. Ball positions and
       the homography are then in frame 0's pixels; everything is moved onto each frame before
       drawing. After a camera cut (no matrix) nothing is drawn.
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise IOError(f"Could not open {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    scale = min(w, h) / 720.0
    thresholds = thresholds or LENGTH_THRESHOLDS

    H = res["H"]
    flight = delivery_flight(ann["ball"])
    fs = sorted(flight)
    tb = float(res["bounce_frame"])
    bpx = np.array(res["bounce_px"], dtype=float)
    estimated = bool(res.get("estimated"))
    first, last = (fs[0], fs[-1]) if fs else (tb, tb)
    # after the bounce, draw only until the ball could have reached the batter (at >= 20 m/s,
    # plus a few frames): anything later is the shot, which the tracker may have followed
    dist0 = max(0.0, float(res["distance_from_stumps_m"]))
    last = min(last, tb + dist0 / 20.0 * fps + 3)
    pre_t, pre_xy = _smooth_path(flight, first, tb, end_px=bpx)
    post_t, post_xy = (np.zeros(0), np.zeros((0, 2))) if estimated else _smooth_path(flight, tb, last, start_px=bpx)
    r_px = float(res.get("ball_radius_px") or 0) or 4.0 * scale
    tube_w = int(np.clip(1.6 * r_px, 3, 14 * scale + 3))

    # pitch mark: an ellipse on the pitch (15 cm radius) seen through the homography
    mx, my = res["bounce_pitch_m"]
    ang = np.linspace(0, 2 * np.pi, 36)
    mark = _pitch_poly(H, np.c_[mx + 0.15 * np.cos(ang), my + 0.15 * np.sin(ang)])
    ring = _pitch_poly(H, np.c_[mx + 0.30 * np.cos(ang), my + 0.30 * np.sin(ang)])

    # length zones across the pitch, from the batter's stumps out to 10 m (the "short" band
    # stops there so the bowler's half stays clean)
    zones, lo, end = [], 0.0, 10.0
    hw = PITCH_WIDTH / 2
    for name, hi in thresholds:
        top = min(hi, end)
        zones.append((name, _pitch_poly(H, [[-hw, lo], [hw, lo], [hw, top], [-hw, top]])))
        lo = top
        if top >= end:
            break

    dist = res["distance_from_stumps_m"]
    cls = res.get("length_class") or classify_length(dist, thresholds) or ""
    title = f"{dist:.1f} m"
    sub = cls.upper() + ("  (hidden bounce, estimated)" if estimated else "")
    chip = tuple(int(0.55 * c + 0.45 * 255) for c in ZONE_BGR.get(cls, OV_CLAY))
    inset = _inset(dict(res, length_class=cls), thresholds, h * (0.36 if h > w else 0.5), scale)
    fade = max(1, int(0.25 * fps))

    f_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f_idx += 1
        since = f_idx - tb
        if G is not None:
            M = G.get(f_idx)
            if M is None:                       # camera cut: no overlay
                out.write(frame)
                continue
            Minv = np.linalg.inv(M)
            zf = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))      # frame-0 pixels per pixel of this frame
            tw = int(np.clip(tube_w / max(zf, 1e-3), 3, 14 * scale + 3))

            def tf(P, Minv=Minv):
                P = np.asarray(P, dtype=np.float64).reshape(-1, 1, 2)
                return cv2.perspectiveTransform(P, Minv).reshape(-1, 2)
        else:
            tw = tube_w

            def tf(P):
                return np.asarray(P, dtype=np.float64).reshape(-1, 2)

        def ip(P):
            return np.round(tf(P)).astype(np.int32)
        if show_zones and since >= 0:
            a = min(1.0, (since + 1) / fade)
            ov = frame.copy()
            for name, poly in zones:
                cv2.fillPoly(ov, [ip(poly)], ZONE_BGR.get(name, OV_CLAY), cv2.LINE_AA)
            _blend(frame, ov, 0.07 * a)
            for name, poly in zones:
                if name == cls:
                    ov = frame.copy()
                    cv2.fillPoly(ov, [ip(poly)], ZONE_BGR.get(name, OV_CLAY), cv2.LINE_AA)
                    _blend(frame, ov, 0.25 * a)
                    cv2.polylines(frame, [ip(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
        if show_calibration:
            for name, pp in ann["pitch_points"].items():
                px, py = tf(pp)[0]
                cv2.drawMarker(frame, (int(px), int(py)), (0, 255, 255), cv2.MARKER_CROSS, int(10 * scale) + 4, 1)
        # flight, drawn up to the current frame
        if len(pre_t):
            _tube(frame, tf(pre_xy[pre_t <= f_idx]) if (pre_t <= f_idx).any() else pre_xy[:0], OV_WHITE, tw)
        if len(post_t) and f_idx >= tb:
            _tube(frame, tf(post_xy[post_t <= f_idx]) if (post_t <= f_idx).any() else post_xy[:0], OV_RED, tw)
        if since >= 0:
            if since < 2 * fade:                                         # a ring that settles on the mark
                k = since / (2 * fade)
                rr = _pitch_poly(H, np.c_[mx + (0.6 - 0.45 * k) * np.cos(ang), my + (0.6 - 0.45 * k) * np.sin(ang)])
                cv2.polylines(frame, [ip(rr)], True, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
            ov = frame.copy()
            cv2.fillPoly(ov, [ip(mark)], OV_RED, cv2.LINE_AA)
            _blend(frame, ov, 0.9)
            cv2.polylines(frame, [ip(mark)], True, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
            cv2.polylines(frame, [ip(ring)], True, (255, 255, 255), 1, cv2.LINE_AA)
            _label_card(frame, title, sub, chip, scale)
            ih, iw = inset.shape[:2]
            m = int(12 * scale)
            frame[h - ih - m:h - m, w - iw - m:w - m] = inset
        out.write(frame)

    cap.release()
    out.release()
    return str(out_path)
