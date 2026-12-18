"""
src/pipeline.py
---------------
The whole system in one place: video -> ball positions -> bounce -> metres -> length class.
Used by the Streamlit dashboard (app/app.py) and for batch testing all clips.

Ball positions come from either:
  - "model":  our trained YOLO detector + tracker (fully automatic), or
  - "clicks": the hand-clicked positions (ground truth).
Either way, the pitch calibration (crease points) comes from the clip's annotation file.

Batch test for the report (all labelled clips, automatic vs manual):
    python src/pipeline.py --all
-> data/output/results/all_clips.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce as B  # noqa: E402
import ball_track as T  # noqa: E402
import camera_motion as CM  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "clips"
ANNS = ROOT / "data" / "annotations"
OUT = ROOT / "data" / "output" / "results"


def available_models() -> list:
    """Trained ball models in weights/, newest version first (ball_v2_best.pt before ball_v1_best.pt)."""
    def ver(p):
        try:
            return int(p.stem.split("_")[1].lstrip("v"))
        except (IndexError, ValueError):
            return 0
    return sorted((ROOT / "weights").glob("ball_v*_best.pt"), key=ver, reverse=True)


DEFAULT_MODEL = (available_models() or [ROOT / "weights" / "ball_v1_best.pt"])[0]
IMGSZ = 640  # the size the model was trained at; it tracked best there


def labelled_clips() -> list:
    """Clip ids that have both a video and marked crease points."""
    out = []
    for a in sorted(ANNS.glob("*.json")):
        try:
            ann = B.load_annotation(a)
        except Exception:
            continue
        video = CLIPS / ann.get("video", f"{a.stem}.mp4")
        if video.exists() and len(ann.get("pitch_points", {})) >= 4:
            out.append(a.stem)
    return out


_LONG = {}


def _is_long(video: Path) -> bool:
    import deliveries as DL
    key = (video.name, int(video.stat().st_mtime))
    if key not in _LONG:
        _LONG[key] = DL.is_long(video)
    return _LONG[key]


def all_clips() -> list:
    """Every single-delivery clip in data/clips (long videos are listed by long_videos())."""
    return sorted(p.stem for p in CLIPS.glob("*.mp4") if not _is_long(p))


# --------------------------------------------------------------------------- long videos
LONG = OUT / "long"


def long_videos() -> list:
    """Videos in data/clips longer than deliveries.LONG_SECONDS: several deliveries each."""
    return sorted(p.stem for p in CLIPS.glob("*.mp4") if _is_long(p))


def long_info(clip_id: str):
    """The saved split of a long video, or None if it hasn't been split yet."""
    f = LONG / f"{clip_id}.json"
    if not f.exists():
        return None
    info = json.loads(f.read_text())
    video = CLIPS / f"{clip_id}.mp4"
    if info.get("video_mtime") != int(video.stat().st_mtime):
        return None          # the video was replaced: split again
    return info


def _long_detections(clip_id: str):
    """Detections for the whole long video if they were already computed (any model), else None."""
    video = CLIPS / f"{clip_id}.mp4"
    best = None
    for f in (OUT / "cache").glob(f"{clip_id}_ball_v*_best_{int(video.stat().st_mtime)}_*.json"):
        if best is None or f.stat().st_mtime > best.stat().st_mtime:
            best = f
    if best is None:
        return None, None
    return {int(k): [tuple(d) for d in v] for k, v in json.loads(best.read_text()).items()}, best


def split_long(clip_id: str, progress=None) -> dict:
    """
    Find the deliveries in a long video and save each as data/clips/<clip_id>_dNN.mp4.
    Detections already computed for the long video are reused, so no frame is detected twice.
    """
    import deliveries as DL
    video = CLIPS / f"{clip_id}.mp4"
    n, fps = DL.video_info(video)
    dets, cache_file = _long_detections(clip_id)
    say = progress or (lambda f, t: None)
    found = DL.find_deliveries(video, dets, progress=lambda f: say(0.5 * f, "Looking for deliveries"))
    for old in CLIPS.glob(f"{clip_id}_d[0-9][0-9].mp4"):
        old.unlink()
    paths = DL.write_clips(video, found, CLIPS, clip_id,
                           progress=lambda f: say(0.5 + 0.5 * f, "Saving one clip per delivery"))
    items = []
    for d, path in zip(found, paths):
        sub = path.stem
        items.append(dict(d, id=sub, start_s=round(d["start"] / fps, 1)))
        if dets is not None:
            # name the slice exactly like detections() would, so it is used as the cache
            parts = cache_file.stem.split("_")          # clip_006_ball_v1_best_<video>_<model>_<imgsz>
            model_part = "_".join(parts[2:5])
            model_mtime, imgsz = parts[-2], parts[-1]
            name = f"{sub}_{model_part}_{int(path.stat().st_mtime)}_{model_mtime}_{imgsz}.json"
            sl = {str(k - d["start"]): v for k, v in dets.items() if d["start"] <= k <= d["end"]}
            (OUT / "cache" / name).write_text(json.dumps(sl))
    info = {"clip_id": clip_id, "video_mtime": int(video.stat().st_mtime), "fps": fps, "frames": n,
            "deliveries": items}
    LONG.mkdir(parents=True, exist_ok=True)
    (LONG / f"{clip_id}.json").write_text(json.dumps(info, indent=1))
    return info


def track_only(clip_id: str, model_path=DEFAULT_MODEL, imgsz=IMGSZ) -> dict:
    """Ball path and bounce in the picture without crease points (so no metres)."""
    track = T.track_ball(detections(clip_id, model_path, imgsz))
    out = {"ball": B.delivery_flight(track) if track else {}}
    try:
        b = B.detect_bounce(track)
        out.update(bounce_frame=b["bounce_frame"], bounce_px=b["bounce_px"])
    except Exception:
        pass
    return out


def short_reason(err: Exception | str) -> str:
    """Plain-language reason why a delivery has no length."""
    e = str(err)
    if "crease lines could not be found" in e or "no marked crease" in e:
        return "crease not found"
    if "No bounce found" in e:
        return "no bounce in the ball path"
    if "Full toss" in e:
        return "full toss (no bounce)"
    if "tracked points" in e or "No ball positions" in e:
        return "ball not tracked well enough"
    return e[:60]


def delivery_result(clip_id: str, source="model", model_path=DEFAULT_MODEL, thresholds=None) -> dict:
    """
    analyse() for one delivery of a long video, but never fails: if there is no length, the ball
    path (and bounce in the picture, if found) is still returned with a short reason in "note".
    """
    try:
        r = analyse(clip_id, source, model_path, thresholds=thresholds)
        if r["distance_m"] < -0.5 or r["distance_m"] > 22:
            raise ValueError("crease points don't fit this delivery (camera moved?)")
        r["note"] = ""
        return r
    except Exception as e:
        out = track_only(clip_id, model_path) if source == "model" else {"ball": {}}
        out["note"] = short_reason(e)
        return out


def tracked_long_video(clip_id: str, results: dict, out_dir=None, width=960, progress=None) -> Path:
    """
    The whole long video with each delivery's own ball path drawn on it. The markers are cleared
    when the next delivery starts. results: {delivery_id: analyse() result or error text}.
    """
    import cv2
    from live_demo import to_h264
    info = long_info(clip_id)
    video = CLIPS / f"{clip_id}.mp4"
    out_dir = Path(out_dir or OUT / "videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = width / w0
    size = (width, int(round(h0 * s / 2)) * 2)
    raw = out_dir / f"{clip_id}_all_deliveries.mp4"
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    plan = []
    for k, d in enumerate(info["deliveries"]):
        r = results.get(d["id"]) or {"ball": {}, "note": "not analysed"}
        cam = r.get("cam") if "res" in r else None
        if "res" in r:
            ball = B.delivery_flight(r["ann"]["ball"])
            label = f"Delivery {k + 1}: pitched {r['distance_m']:.1f} m, {r['length_class']}"
            bf, bp = r["res"]["bounce_frame"], r["res"]["bounce_px"]
        else:
            ball = r.get("ball", {})
            label = f"Delivery {k + 1}: length unknown ({r['note']})"
            bf, bp = r.get("bounce_frame"), r.get("bounce_px")
        pts = {int(f) + d["start"]: (x * s, y * s) for f, (x, y) in ball.items()}
        bounce = (bf + d["start"], (bp[0] * s, bp[1] * s)) if bp is not None else None
        # keep the marks only while the ball is in flight (+ about half a second): TV cameras pan
        # or zoom right after the shot, and the marks would then sit on the wrong part of the picture
        show_until = (max(pts) + int(0.6 * fps)) if pts else -1
        plan.append((d["start"], d["end"], pts, bounce, label, show_until, cam, s))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    red, white = (30, 38, 179), (255, 255, 255)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        for a, b, pts, bounce, label, show_until, cam, sc in plan:
            if not (a <= i <= b):
                continue
            seen = [pts[j] for j in sorted(pts) if j <= i] if i <= show_until else []
            if cam is not None and (seen or bounce):
                M = cam.get(i - a)
                if M is None:
                    seen, bounce = [], None
                else:
                    # scaled frame-0 pixels -> this frame's scaled pixels
                    Sm = np.diag([sc, sc, 1.0])
                    Mi = Sm @ np.linalg.inv(M) @ np.linalg.inv(Sm)

                    def mv(q, Mi=Mi):
                        v = Mi @ np.array([q[0], q[1], 1.0])
                        return (v[0] / v[2], v[1] / v[2])
                    seen = [mv(q) for q in seen]
                    if bounce:
                        bounce = (bounce[0], mv(bounce[1]))
            for p, q in zip(seen, seen[1:]):
                cv2.line(f, tuple(map(int, p)), tuple(map(int, q)), (0, 215, 255), 2, cv2.LINE_AA)
            if seen:
                cv2.circle(f, tuple(map(int, seen[-1])), 6, (0, 215, 255), 2, cv2.LINE_AA)
            if bounce and bounce[0] <= i <= show_until:
                c = tuple(map(int, bounce[1]))
                cv2.circle(f, c, 11, red, -1, cv2.LINE_AA)
                cv2.circle(f, c, 11, white, 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(f, (16, 16), (40 + tw, 30 + th + 14), (46, 59, 15), -1)
            cv2.putText(f, label, (28, 26 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.75, white, 2, cv2.LINE_AA)
        wr.write(f)
        if progress and i % 250 == 0:
            progress(min(i / n, 1.0))
        i += 1
    wr.release()
    cap.release()
    return to_h264(raw)


def camera_path(clip_id: str) -> dict:
    """
    How the TV camera zoomed/panned during the clip (src/camera_motion.py), cached on disk.
    {"G": {frame: 3x3 matrix onto frame 0, or None after a cut}, "zoom": {...}, "moved": bool}
    """
    video = CLIPS / f"{clip_id}.mp4"
    cache = OUT / "cache" / f"{clip_id}_camera_{int(video.stat().st_mtime)}.json"
    if cache.exists():
        c = json.loads(cache.read_text())
    else:
        c = CM.track_camera(video)
        c = {"G": {str(k): (None if v is None else np.asarray(v).tolist()) for k, v in c["G"].items()},
             "zoom": {str(k): v for k, v in c["zoom"].items()}, "moved": c["moved"], "ref": c["ref"]}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(c))
    c["G"] = {int(k): (None if v is None else np.asarray(v, dtype=np.float64)) for k, v in c["G"].items()}
    c["zoom"] = {int(k): v for k, v in c["zoom"].items()}
    return c


def _map_dets(dets: dict, G: dict) -> dict:
    """Detections {frame: [(x, y, conf, w, h)]} moved onto the reference frame."""
    out = {}
    for f, boxes in dets.items():
        M = G.get(int(f))
        if M is None or not boxes:
            continue
        z = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))
        mapped = []
        for (x, y, c, w, h) in boxes:
            q = M @ np.array([x, y, 1.0])
            mapped.append((float(q[0] / q[2]), float(q[1] / q[2]), c, w * z, h * z))
        out[f] = mapped
    return out


def to_frame(result: dict, frame: int, pts):
    """Reference-frame pixels of an analysed delivery -> pixels in `frame` of the video
    (the same points if the camera didn't move). None if the camera path doesn't reach that frame."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    cam = result.get("cam")
    if not cam:
        return pts
    return CM.from_reference(cam, frame, pts)


def load_ann(clip_id: str) -> dict:
    """The clip's annotation if it has one, else a blank one built from the video itself."""
    path = ANNS / f"{clip_id}.json"
    if path.exists():
        ann = B.load_annotation(path)
        ann.setdefault("ball", {})
        ann.setdefault("pitch_points", {})
        return ann
    import cv2
    cap = cv2.VideoCapture(str(CLIPS / f"{clip_id}.mp4"))
    ann = {"clip_id": clip_id, "video": f"{clip_id}.mp4", "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
           "frame_size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))],
           "pitch_points": {}, "ball": {}}
    cap.release()
    return ann


def auto_crease(clip_id: str, cam: dict = None) -> dict:
    """Automatic crease detection (src/crease_detect.py), cached on disk per clip version.
    cam: camera path; if the camera moved, the frames are lined up on frame 0 first and the
    points are in frame 0's pixels."""
    import crease_detect as CD
    video = CLIPS / f"{clip_id}.mp4"
    tag = "_stab" if cam else ""
    cache = OUT / "cache" / f"{clip_id}_crease{tag}_{int(video.stat().st_mtime)}.json"
    if cache.exists():
        r = json.loads(cache.read_text())
        r["pitch_points"] = {k: tuple(v) for k, v in r["pitch_points"].items()}
        return r
    rank = {"high": 3, "medium": 2, "low": 1, "failed": 0}
    if cam:
        # only the start of the clip, while the camera is still wide (before it zooms in)
        wide = [f for f, z in sorted(cam["zoom"].items()) if z >= 0.6 and cam["G"].get(f) is not None]
        end = max(wide[:60]) if wide else 25
        r = CD.detect(video, end=end, G=cam["G"])
    else:
        r = CD.detect(video)
        if rank[r["confidence"]] < 2:
            # TV cameras often pan or zoom after the shot is played: try only the still start of the clip
            for end in (50, 25):
                try:
                    r2 = CD.detect(video, end=end)
                except Exception:
                    continue
                if rank[r2["confidence"]] > rank[r["confidence"]]:
                    r = r2
    r = {k: v for k, v in r.items() if not k.startswith("_")}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(r))
    return r


def calibration(clip_id: str, ann: dict, crease: str = "auto", cam: dict = None) -> dict:
    """
    Which crease points to use.
    crease="auto":   automatic detection; if it fails or can't check itself (low/failed) and
                     marked points exist, fall back to the marked ones.
    crease="marked": the points marked with the click tool.
    Returns {"pitch_points", "used": "automatic"|"marked", "confidence", "check_m", "note"}.
    """
    marked = ann.get("pitch_points", {})
    if crease == "marked":
        if len(marked) < 4:
            raise ValueError("This clip has no marked crease points. Use automatic crease "
                             "detection or mark them with 4_label_clip.bat.")
        return {"pitch_points": marked, "used": "marked", "confidence": None, "check_m": None, "note": ""}
    a = auto_crease(clip_id, cam)
    conf = a["confidence"]
    if conf in ("high", "medium"):
        return {"pitch_points": a["pitch_points"], "used": "automatic", "confidence": conf,
                "check_m": a["check_m"], "note": ""}
    if len(marked) >= 4:
        why = "could not check itself" if conf == "low" else "did not find the creases"
        return {"pitch_points": marked, "used": "marked", "confidence": conf, "check_m": a["check_m"],
                "note": f"Automatic crease detection {why}, so the marked crease points were used."}
    if conf == "low":
        return {"pitch_points": a["pitch_points"], "used": "automatic", "confidence": conf,
                "check_m": None, "note": "Automatic crease points found but not double-checked "
                "(only 4 points visible). Check the yellow crosses in the video."}
    raise ValueError("The crease lines could not be found automatically in this clip. Mark them "
                     "once with 4_label_clip.bat.")


_MODELS = {}


def load_model(model_path=DEFAULT_MODEL):
    from ultralytics import YOLO
    key = str(model_path)
    if key not in _MODELS:
        _MODELS[key] = YOLO(key)
    return _MODELS[key]


def detections(clip_id: str, model_path=DEFAULT_MODEL, imgsz=IMGSZ) -> dict:
    """Run the detector on every frame, cached on disk (re-runs only if clip or model changed)."""
    ann = load_ann(clip_id)
    video = CLIPS / ann.get("video", f"{clip_id}.mp4")
    model_path = Path(model_path)
    stamp = f"{int(video.stat().st_mtime)}_{int(model_path.stat().st_mtime)}_{imgsz}"
    cache = OUT / "cache" / f"{clip_id}_{model_path.stem}_{stamp}.json"
    if cache.exists():
        return {int(k): [tuple(d) for d in v] for k, v in json.loads(cache.read_text()).items()}
    dets = T.detect_video(load_model(model_path), video, conf=0.05, imgsz=imgsz, ball_class=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({str(k): v for k, v in dets.items()}))
    return dets


def _track(dets: dict, cam) -> dict:
    if cam:
        # screen-fixed things (TV logo, score box) are dropped while still in screen pixels
        return T.track_ball(_map_dets(T.drop_static(T.merge_duplicates(dets)), cam))
    return T.track_ball(dets)


def model_track(clip_id: str, model_path, cam, pitch_points: dict, imgsz=IMGSZ):
    """
    The ball track from the detector, with gap filling as a fallback (src/gap_fill.py).
    If the plain track gives a bounce, it is used as it is. Only when it doesn't (the detector lost
    the ball around the bounce), the missing frames are searched for in the video and the track is
    rebuilt. Returns (dets, track, filled frames used in the track).
    """
    dets = detections(clip_id, model_path, imgsz)
    track = _track(dets, cam)
    try:
        B.analyse_clip({"pitch_points": pitch_points, "ball": track})
        return dets, track, []
    except B.FullToss:
        return dets, track, []
    except Exception:
        pass
    import gap_fill as GF
    ann = load_ann(clip_id)
    video = CLIPS / ann.get("video", f"{clip_id}.mp4")
    filled_dets, filled = GF.fill_gaps(video, dets)
    if not filled:
        return dets, track, []
    track2 = _track(filled_dets, cam)
    try:
        B.analyse_clip({"pitch_points": pitch_points, "ball": track2})
    except B.FullToss:
        pass
    except Exception:
        return dets, track, []          # filling didn't help: keep the plain track (and its error)
    used = sorted(f for f in filled if f in track2)
    return filled_dets, track2, used


def analyse(clip_id: str, source: str = "model", model_path=DEFAULT_MODEL, imgsz=IMGSZ,
            thresholds=None, crease: str = "auto", motion: bool = True) -> dict:
    """
    One delivery, start to finish. Returns a dict with the bounce, length class, the
    ball positions used, which crease points were used, and (when source='model' and
    clicks exist) a comparison with the hand clicks.

    motion=True: if the TV camera zooms or pans during the clip, every ball position is first
    moved back onto frame 0 (where the crease points are), see src/camera_motion.py. All pixel
    positions in the result (ann["ball"], res) are then in frame 0's pixels; use to_frame() to
    draw them on other frames.
    """
    ann = load_ann(clip_id)
    video = CLIPS / ann.get("video", f"{clip_id}.mp4")
    cam = None
    if motion:
        c = camera_path(clip_id)
        cam = c["G"] if c["moved"] else None
    cal = calibration(clip_id, ann, crease, {"G": cam, "zoom": c["zoom"]} if cam else None)
    if source == "clicks" and not ann["ball"]:
        raise ValueError("This clip has no hand-clicked ball positions. Use the trained model.")
    t0 = time.time()
    dets, track = None, None
    clicks = ann["ball"]
    if cam:
        clicks = CM.to_reference(cam, clicks)
        pf = int(ann.get("pitch_frame", 0))       # marked crease points: on this frame (default 0)
        if cal["used"] == "marked" and pf and cam.get(pf) is not None:
            cal = dict(cal, pitch_points={k: tuple(CM.to_reference(cam, {pf: v})[pf])
                                          for k, v in cal["pitch_points"].items()})
    filled = []
    if source == "model":
        dets, track, filled = model_track(clip_id, model_path, cam, cal["pitch_points"], imgsz)
        ball = track
    else:
        ball = clicks
    if not ball:
        raise ValueError("No ball positions found in this clip.")

    used = dict(ann, ball=ball, pitch_points=cal["pitch_points"])
    res = B.analyse_clip(used)
    dist = res["distance_from_stumps_m"]
    out = {
        "clip_id": clip_id,
        "source": source,
        "video": video,
        "ann": used,
        "res": res,
        "dets": dets,
        "track": track,
        "bounce_pitch_m": res["bounce_pitch_m"],
        "distance_m": dist,
        "line_m": res["line_offset_m"],
        "length_class": B.classify_length(dist, thresholds),
        "frames_used": len(B.delivery_flight(ball)),
        "seconds": time.time() - t0,
        "crease": cal,
        "model": Path(model_path).stem.replace("_best", "") if source == "model" else None,
        "speed_kmh": speed_estimate(ball, res, ann.get("fps") or 25.0),
        "cam": cam,
        "camera_moved": bool(cam),
        "filled_frames": filled,
    }
    if source == "model" and ann["ball"] and len(ann["pitch_points"]) >= 4:
        # ground truth = hand clicks + marked crease points (both moved onto frame 0 if the camera moved)
        c = T.compare_to_clicks(T.flight_segment(track, clicks), clicks)
        out.update(found=c["found"], clicked=c["clicked_frames"], error_px=c["mean_error_px"])
        try:
            marked = ann["pitch_points"]
            if cam and int(ann.get("pitch_frame", 0)):
                marked = {k: tuple(CM.to_reference(cam, {int(ann["pitch_frame"]): v})[int(ann["pitch_frame"])])
                          for k, v in marked.items()}
            manual = B.analyse_clip(dict(ann, ball=clicks, pitch_points=marked))["distance_from_stumps_m"]
            out.update(manual_m=manual, manual_class=B.classify_length(manual, thresholds),
                       diff_m=abs(dist - manual))
        except B.FullToss:
            out.update(manual_class="full toss")
    return out


RELEASE_M = 19.5   # assumed release point: about 0.6 m in front of the bowler's stumps (approximate)


def speed_estimate(ball: dict, res: dict, fps: float):
    """
    Not measured any more: always None.

    The old estimate divided the distance from an assumed release point to the bounce by the time
    from the FIRST TRACKED frame to the bounce. The detector rarely sees the ball at release, so the
    first tracked frame is usually several frames late, and at 25 frames a second each missing frame
    adds about 10% to the speed: the numbers came out 160-300 km/h for fast bowlers and spinners alike.
    A reliable speed needs the release frame (a faster camera, or the broadcast's speed graphic read
    off the screen), which this footage doesn't give us.
    """
    return None


def explain_images(result: dict, max_side: int = 520) -> dict:
    """
    Pictures of each step for this delivery (RGB numpy arrays), for the dashboard's
    "how it was measured" section:
      detect: a frame in flight with every box the detector found (white) and the ball it kept (red)
      track:  the tracked flight points on the bounce frame
      topdown: the bounce frame warped to a bird's-eye view of the batter's half with the homography
    The first two are cropped around the ball's path so the small ball is visible.
    """
    import cv2
    ann, res = result["ann"], result["res"]
    flight = B.delivery_flight(ann["ball"])
    fps = ann.get("fps") or 25.0
    stop = res["bounce_frame"] + max(0.0, res["distance_from_stumps_m"]) / 20.0 * fps + 3  # same cut as the video
    flight = {f: p for f, p in flight.items() if f <= stop}
    fs = sorted(flight)
    tb = int(round(res["bounce_frame"]))
    f_mid = fs[max(0, min(len(fs) - 1, len([f for f in fs if f < tb]) - 2))] if fs else tb
    cap = cv2.VideoCapture(str(result["video"]))

    def frame_at(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        return fr if ok else None

    out = {}
    pts = np.array([flight[f] for f in fs], dtype=float) if fs else np.zeros((0, 2))
    if result.get("cam") and len(pts):          # positions are on frame 0: move them onto f_mid
        moved = to_frame(result, f_mid, pts)
        pts = moved if moved is not None else pts
    fr = frame_at(f_mid)
    if fr is not None and len(pts):
        h, w = fr.shape[:2]
        x0, y0 = np.maximum(pts.min(0) - [0.12 * w, 0.10 * h], 0).astype(int)
        x1, y1 = np.minimum(pts.max(0) + [0.12 * w, 0.10 * h], [w, h]).astype(int)
        lw = max(1, int(min(w, h) / 360))
        det = fr.copy()
        boxes = (result.get("dets") or {}).get(f_mid, [])
        for (x, y, c, bw, bh) in boxes:
            bw, bh = max(bw, 8), max(bh, 8)
            cv2.rectangle(det, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)),
                          (255, 255, 255), lw)
        if f_mid in flight:
            cx, cy = to_frame(result, f_mid, [flight[f_mid]])[0]
            cv2.circle(det, (int(cx), int(cy)), 6 * lw + 4, (30, 38, 179), 2 * lw)
        out["detect"] = det[y0:y1, x0:x1]
        out["detect_n"] = len(boxes)
        f_trk = min(tb + 1, fs[-1]) if fs else None
        fb = frame_at(f_trk) if fs else None
        on_trk = to_frame(result, f_trk, [flight[f] for f in fs] + [res["bounce_px"]]) if fs else None
        if fb is not None and on_trk is not None:
            trk = fb.copy()
            for f, q in zip(fs, on_trk[:-1]):
                col = (243, 247, 246) if f <= res["bounce_frame"] else (30, 38, 179)
                cv2.circle(trk, tuple(int(v) for v in q), 2 * lw + 1, col, -1, cv2.LINE_AA)
                cv2.circle(trk, tuple(int(v) for v in q), 2 * lw + 1, (20, 20, 20), 1, cv2.LINE_AA)
            bx, by = on_trk[-1]
            cv2.drawMarker(trk, (int(bx), int(by)), (30, 38, 179), cv2.MARKER_TILTED_CROSS, 10 * lw + 6, 2 * lw)
            out["track"] = trk[y0:y1, x0:x1]
    # bird's-eye view: pitch metres -> pixels, then compose with the image -> pitch homography
    fb = frame_at(tb)
    if fb is not None:
        ppm, hw, top, bottom = 34.0, 2.2, -1.2, 12.0
        S = np.array([[ppm, 0, hw * ppm], [0, ppm, -top * ppm], [0, 0, 1]])
        size = (int(2 * hw * ppm), int((bottom - top) * ppm))
        Hf = res["H"] @ (result["cam"][tb] if result.get("cam") and result["cam"].get(tb) is not None
                         else np.eye(3))
        topd = cv2.warpPerspective(fb, S @ Hf, size, flags=cv2.INTER_LINEAR, borderValue=(242, 245, 243))
        bx, by = res["bounce_pitch_m"]
        c = (int((bx + hw) * ppm), int((by - top) * ppm))
        cv2.circle(topd, c, 9, (30, 38, 179), -1, cv2.LINE_AA)
        cv2.circle(topd, c, 9, (255, 255, 255), 2, cv2.LINE_AA)
        for m in (B.POPPING_OFFSET,):
            cv2.line(topd, (0, int((m - top) * ppm)), (size[0], int((m - top) * ppm)), (255, 255, 255), 1)
        out["topdown"] = topd
    cap.release()
    for k in ("detect", "track", "topdown"):
        if k in out:
            im = out[k]
            sc = max_side / max(im.shape[:2])
            if sc < 1:
                im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            out[k] = im[:, :, ::-1].copy()   # BGR -> RGB for the dashboard
    return out


def annotated_video(result: dict, out_dir=None, thresholds=None) -> Path:
    """Video with ball path, bounce marker and pitch inset; re-encoded so browsers play it."""
    from live_demo import to_h264
    out_dir = Path(out_dir or OUT / "videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = dict(result["res"], length_class=result["length_class"])
    raw = B.write_annotated_video(result["video"], result["ann"], res,
                                  out_dir / f"{result['clip_id']}_{result.get('model') or result['source']}.mp4",
                                  thresholds=thresholds, G=result.get("cam"))
    return to_h264(Path(raw))


def all_clips_table(model_path=DEFAULT_MODEL, thresholds=None, progress=None):
    """Automatic vs manual for every labelled clip: the accuracy table for the report."""
    import pandas as pd
    rows = []
    clips = all_clips()
    for i, cid in enumerate(clips):
        if progress:
            progress(i, len(clips), cid)
        row = {"clip": cid}
        try:
            r = analyse(cid, "model", model_path, thresholds=thresholds)
            row.update({
                "crease": f"{r['crease']['used']} ({r['crease']['confidence'] or 'marked'})",
                "ball found": f"{r.get('found', '-')}/{r.get('clicked', '-')}",
                "found %": round(100 * r["found"] / r["clicked"]) if r.get("clicked") else None,
                "error (px)": round(r["error_px"], 1) if r.get("error_px") == r.get("error_px") else None,
                "bounce auto (m)": round(r["distance_m"], 2),
                "bounce manual (m)": round(r["manual_m"], 2) if "manual_m" in r else None,
                "difference (m)": round(r["diff_m"], 2) if "diff_m" in r else None,
                "class auto": r["length_class"],
                "class manual": r.get("manual_class"),
                "class match": (r["length_class"] == r.get("manual_class")) if "manual_class" in r else None,
            })
        except Exception as e:
            row.update({"bounce auto (m)": None, "note": f"failed: {str(e)[:80]}"})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the pipeline")
    ap.add_argument("--clip", help="one clip id")
    ap.add_argument("--source", default="model", choices=["model", "clicks"])
    ap.add_argument("--all", action="store_true", help="accuracy table for every labelled clip")
    a = ap.parse_args()
    if a.all:
        df = all_clips_table(progress=lambda i, n, c: print(f"[{i + 1}/{n}] {c}"))
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / "all_clips.csv", index=False)
        print(df.to_string(index=False))
        d = df["difference (m)"].dropna()
        if len(d):
            print(f"\nBounce difference over {len(d)} clips: median {d.median():.2f} m, max {d.max():.2f} m")
        print("Saved", OUT / "all_clips.csv")
    elif a.clip:
        r = analyse(a.clip, a.source)
        print(f"{a.clip}: bounce {r['distance_m']:.2f} m -> {r['length_class']}")
