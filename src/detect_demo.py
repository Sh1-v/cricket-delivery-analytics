"""
src/detect_demo.py
------------------
Automatic ball detection + tracking on a real clip (run via 8_detect_ball.bat).

1. Runs a pretrained YOLO model on every frame and keeps the "sports ball" boxes.
   (Pretrained on the COCO dataset; NOT yet fine-tuned on cricket. Later, pass
   --model weights/ball_v1_best.pt --ball-class 0 to use our own trained model.)
2. Tracks the ball through the delivery (src/ball_track.py).
3. Compares the automatic track with our hand clicks (ground truth).
4. Finds the bounce from the AUTOMATIC track and compares it with the manual bounce.

Outputs in data/output/detection/: tracking video, manual-vs-auto plot, summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce as B  # noqa: E402
import ball_track as T  # noqa: E402
from live_demo import to_h264, open_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Automatic ball detection + tracking demo")
    ap.add_argument("--clip", default="clip_001")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained COCO model, or our trained best.pt")
    ap.add_argument("--ball-class", type=int, default=32, help="32 = 'sports ball' in COCO; 0 for our own model")
    ap.add_argument("--imgsz", type=int, default=1280, help="bigger helps with the tiny ball")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()

    clip = ROOT / "data" / "clips" / f"{a.clip}.mp4"
    ann_path = ROOT / "data" / "annotations" / f"{a.clip}.json"
    out = ROOT / "data" / "output" / "detection"
    out.mkdir(parents=True, exist_ok=True)
    ann = B.load_annotation(ann_path)

    from ultralytics import YOLO
    print(f"Loading {a.model} (downloads once, ~6 MB)...")
    model = YOLO(a.model)
    print(f"Detecting the ball in every frame of {clip.name} (imgsz {a.imgsz}). This takes a minute or two on a laptop...")
    t0 = time.time()
    dets = T.detect_video(model, clip, conf=a.conf, imgsz=a.imgsz, ball_class=a.ball_class)
    secs = time.time() - t0
    n_frames = len(dets)

    # How often did the detector see the ball at all, in the frames we clicked?
    raw_hits = 0
    for f, (cx, cy) in ann["ball"].items():
        if any(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 <= 15 for (x, y, *_ ) in dets.get(f, [])):
            raw_hits += 1

    (out / "detections.json").write_text(json.dumps({str(k): v for k, v in dets.items()}))
    tracks = T.all_tracks(dets)
    print(f"Found {len(tracks)} separate ball track(s); using the one that travels furthest as the delivery.")
    track = T.track_ball(dets)
    flight = T.flight_segment(track, ann["ball"])
    cmp = T.compare_to_clicks(flight, ann["ball"], tol_px=15)
    manual = B.analyse_clip(ann)["distance_from_stumps_m"]
    try:
        auto = B.analyse_clip(dict(ann, ball=flight))["distance_from_stumps_m"]
    except Exception as e:
        auto = None
        print("Automatic bounce not possible:", e)

    video = to_h264(Path(T.write_detection_video(clip, dets, track, out / f"{a.clip}_tracking.mp4", ann["ball"])))

    import matplotlib
    matplotlib.use("Agg")  # save files only; no window needed
    import matplotlib.pyplot as plt
    f = sorted(ann["ball"])
    plt.figure(figsize=(8, 4))
    plt.plot(f, [ann["ball"][k][1] for k in f], "o", color="#1baf7a", ms=8, label="hand clicks (ground truth)")
    ft = sorted(flight)
    if ft:
        plt.plot(ft, [flight[k][1] for k in ft], "x-", color="#eb6834", ms=9, label="automatic track")
    plt.gca().invert_yaxis()
    plt.xlabel("Frame"); plt.ylabel("Ball height on screen (pixel y, up = higher)")
    plt.title(f"{a.clip}: automatic detection vs hand clicks", loc="left")
    plt.legend(frameon=False); plt.grid(alpha=0.3); plt.tight_layout()
    plot = out / f"{a.clip}_manual_vs_auto.png"
    try:
        plt.savefig(plot, dpi=150)
    except OSError:  # file still open in a viewer (Windows locks it): save under a new name
        plot = out / f"{a.clip}_manual_vs_auto_{time.strftime('%H%M%S')}.png"
        plt.savefig(plot, dpi=150)

    summary = {
        "clip": a.clip, "model": a.model, "imgsz": a.imgsz, "frames": n_frames,
        "seconds": round(secs, 1), "ms_per_frame": round(1000 * secs / max(n_frames, 1)),
        "clicked_frames": cmp["clicked_frames"],
        "detector_hits_in_clicked_frames": raw_hits,
        "tracker_found": cmp["found"], "tracker_found_pct": round(100 * cmp["found_rate"]),
        "mean_error_px": None if cmp["mean_error_px"] != cmp["mean_error_px"] else round(cmp["mean_error_px"], 1),
        "bounce_manual_m": round(manual, 2), "bounce_auto_m": None if auto is None else round(auto, 2),
        "bounce_difference_m": None if auto is None else round(abs(auto - manual), 2),
    }
    try:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    except OSError:
        (out / f"summary_{time.strftime('%H%M%S')}.json").write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 60)
    print(f" Model: {a.model}   ({summary['ms_per_frame']} ms per frame)")
    print(f" Detector saw the ball in {raw_hits} of {cmp['clicked_frames']} clicked frames")
    print(f" Tracker followed it in   {cmp['found']} of {cmp['clicked_frames']} frames"
          f"  ({summary['tracker_found_pct']}%), mean error {summary['mean_error_px']} px")
    print(f" Bounce: manual {manual:.2f} m  |  automatic "
          + ("not found" if auto is None else f"{auto:.2f} m  (difference {abs(auto - manual):.2f} m)"))
    print("=" * 60)
    print(" Files:", out)
    if not a.no_open:
        open_file(video)
        open_file(plot)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        err = traceback.format_exc()
        print(err)
        log = ROOT / "data" / "output" / "detection" / "error_log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(err)
        print("The error was saved to", log)
        sys.exit(1)
