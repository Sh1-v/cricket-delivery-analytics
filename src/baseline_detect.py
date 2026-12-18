"""
src/baseline_detect.py
----------------------
Runs a pretrained YOLO model (COCO classes, e.g. yolov8n.pt) on one delivery clip,
saves an annotated video, and counts frames where something was detected as a ball.

    pip install ultralytics      (large download, only needed for this script)
    python src/baseline_detect.py --clip data/clips/clip_001.mp4

What the numbers mean: "frames with a ball detection" counts ANY box labelled as a
ball, including false detections. It is not recall (that needs hand-labelled frames
to compare against), and the ball is not visible in every frame anyway. Watch the
annotated video before quoting any number in the report.
"""

import argparse
from pathlib import Path

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

BALL_NAMES = {"sports ball", "ball", "cricket ball", "cricket-ball"}
PERSON_NAMES = {"person", "player"}


def run_baseline_detection(clip_path, output_path=None, model_name="yolov8n.pt",
                           conf_threshold=0.20, imgsz=1280) -> dict:
    if YOLO is None:
        raise ImportError("ultralytics is not installed. Run: pip install ultralytics")
    clip_file = Path(clip_path)
    if not clip_file.exists():
        raise FileNotFoundError(f"Clip not found: {clip_path}")
    if output_path is None:
        output_path = str(Path("data/output") / f"{clip_file.stem}_baseline.mp4")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(clip_file))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    ball_frames = person_frames = idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        res = model.predict(frame, conf=conf_threshold, imgsz=imgsz, verbose=False)[0]
        # Match on class NAMES, not ID numbers: IDs change once we fine-tune our own model
        names = [model.names[int(c)].lower() for c in res.boxes.cls.tolist()]
        confs = res.boxes.conf.tolist()
        ball_confs = [c for n, c in zip(names, confs) if n in BALL_NAMES]
        persons = sum(n in PERSON_NAMES for n in names)
        ball_frames += bool(ball_confs)
        person_frames += persons > 0

        vis = res.plot()
        text = (f"Frame {idx}/{total} | Ball: {'YES (%.2f)' % max(ball_confs) if ball_confs else 'no'}"
                f" | People: {persons}")
        cv2.rectangle(vis, (0, 0), (w, 42), (20, 20, 20), -1)
        cv2.putText(vis, text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if ball_confs else (0, 0, 255), 2, cv2.LINE_AA)
        out.write(vis)
    cap.release()
    out.release()

    pct = 100.0 * ball_frames / total if total else 0.0
    print(f"\nClip: {clip_file.name}  |  model: {model_name}  |  imgsz: {imgsz}")
    print(f"Frames with a ball detection: {ball_frames}/{total} ({pct:.1f}%)  <- includes false detections")
    print(f"Frames with people: {person_frames}/{total}")
    print(f"Annotated video: {output_path}  (check it before drawing conclusions)")
    return {"total_frames": total, "ball_frames": ball_frames, "person_frames": person_frames,
            "ball_frame_pct": pct, "output_path": output_path}


def main():
    ap = argparse.ArgumentParser(description="Pretrained YOLO baseline on one clip.")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280, help="larger helps with the small ball")
    a = ap.parse_args()
    run_baseline_detection(a.clip, a.output, a.model, a.conf, a.imgsz)


if __name__ == "__main__":
    main()
