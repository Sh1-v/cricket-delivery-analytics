"""
src/ball_dataset.py
-------------------
Turns the ball positions you clicked with click_tool.py into a YOLO training
dataset, so the clicking you already did doubles as labelling.

For every frame where you clicked the ball, it saves the frame as a .jpg and a
YOLO label file with one box (class 0 = "ball") centred on your click.

    python src/ball_dataset.py --test-clips clip_005

Output: datasets/ball/ with images/{train,val,test} and labels/{train,val,test}
and a data.yaml that Ultralytics YOLO can train on.

Honest evaluation: whole clips listed in --test-clips go ONLY into "test", so the
model is tested on deliveries it never saw during training. "val" is a random 15%
of the training clips' frames, used only to monitor training.

Box size: we only clicked the ball's centre, not its outline. The box is a square
of about 3 ball-radii, with the radius estimated from the pitch calibration (the
ball is 7.2 cm across). That's slightly generous on purpose, since a box a bit too
big trains better than one that cuts the ball off.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

import bounce as B

CLASS_NAME = "ball"
BALL_NAMES = {"ball", "cricket ball", "cricket-ball", "cricketball", "cricket_ball", "sports ball"}


def estimate_box_px(ann: dict, frame_h: int) -> float:
    """Side of the square label box, in pixels, for one clip."""
    try:
        H, _ = B.compute_homography(ann["pitch_points"])
        bx = B.detect_bounce(ann["ball"])["bounce_px"]
        _, r_px = B.ground_contact_px(H, bx)
        if 1.5 <= r_px <= 40:
            return max(10.0, 3.0 * r_px)
    except Exception:
        pass
    return max(10.0, 14.0 * frame_h / 1080.0)  # fallback: ~14 px box at 1080p


def read_frames(clip_path) -> list:
    cap = cv2.VideoCapture(str(clip_path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def yolo_line(cx, cy, box, w, h) -> str:
    return f"0 {cx / w:.6f} {cy / h:.6f} {box / w:.6f} {box / h:.6f}\n"


def build_from_clicks(clips_dir, ann_dir, out_dir, test_clips=(), val_fraction=0.15,
                      seed=0, include_practice=False, repeat=1, negatives=0) -> dict:
    """
    Write frames + labels for every annotated clip. Returns counts per split.
    repeat:    copies of each training frame (our clips are few next to thousands of public
               images; YOLO's random augmentation makes each copy look a bit different).
    negatives: per training clip, up to this many run-up frames from before the first click,
               saved with an EMPTY label, so the model learns that hands/shoes are not the ball.
    """
    clips_dir, ann_dir, out_dir = Path(clips_dir), Path(ann_dir), Path(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    counts = {"train": 0, "val": 0, "test": 0}
    per_clip = []
    for ann_path in sorted(ann_dir.glob("*.json")):
        ann = B.load_annotation(ann_path)
        cid = ann.get("clip_id", ann_path.stem)
        if cid.startswith("practice") and not include_practice:
            continue
        clip_path = clips_dir / ann.get("video", f"{cid}.mp4")
        if not clip_path.exists():
            print(f"[dataset] {cid}: video not found at {clip_path}, skipped")
            continue
        if not ann["ball"]:
            print(f"[dataset] {cid}: no ball clicks, skipped")
            continue
        frames = read_frames(clip_path)
        h, w = frames[0].shape[:2]
        box = estimate_box_px(ann, h)
        is_test = cid in set(test_clips)
        n = 0
        # also the ball after the bat, when labelled: more examples of what the ball looks like
        after = {int(k): tuple(v) for k, v in ann.get("ball_after_contact", {}).items()}
        for f_idx, (cx, cy) in sorted({**ann["ball"], **after}.items()):
            if f_idx >= len(frames):
                continue
            split = "test" if is_test else ("val" if rng.random() < val_fraction else "train")
            copies = repeat if split == "train" else 1
            for k in range(copies):
                name = f"{cid}_f{f_idx:04d}" + (f"_r{k}" if k else "")
                cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"), frames[f_idx],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_dir / "labels" / split / f"{name}.txt").write_text(yolo_line(cx, cy, box, w, h))
                counts[split] += 1
            n += 1
        if negatives and not is_test:
            first = min(ann["ball"])
            cands = list(range(0, max(0, first - 10), 4))[-negatives:]
            for f_idx in cands:
                name = f"{cid}_neg{f_idx:04d}"
                cv2.imwrite(str(out_dir / "images" / "train" / f"{name}.jpg"), frames[f_idx],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_dir / "labels" / "train" / f"{name}.txt").write_text("")
                counts["train"] += 1
        per_clip.append((cid, "test" if is_test else "train/val", n, round(box, 1), f"{w}x{h}"))

    if counts["val"] == 0 and counts["train"] > 1:
        # make sure val isn't empty (YOLO needs it): move one train image
        img = sorted((out_dir / "images" / "train").glob("*.jpg"))[0]
        shutil.move(str(img), out_dir / "images" / "val" / img.name)
        lab = out_dir / "labels" / "train" / (img.stem + ".txt")
        shutil.move(str(lab), out_dir / "labels" / "val" / lab.name)
        counts["train"] -= 1
        counts["val"] += 1

    print("[dataset] clip       split      frames  box_px  size")
    for row in per_clip:
        print("[dataset] %-10s %-10s %6d  %6s  %s" % row)
    return counts


def merge_roboflow(rf_dir, out_dir, prefix="rf", max_per_split=None, seed=0) -> int:
    """
    Add a dataset downloaded from Roboflow Universe in YOLO format.
    Keeps only ball classes (renumbered to 0); other classes (stumps etc.) are dropped.
    Its 'test' split is added to 'val' so our own clips stay the only test set.
    max_per_split: use only a random sample of this many images per split (faster fine-tuning).
    """
    import yaml  # installed with ultralytics

    rf_dir, out_dir = Path(rf_dir), Path(out_dir)
    cfg = yaml.safe_load((rf_dir / "data.yaml").read_text())
    names = cfg["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    keep = {i for i, n in enumerate(names) if str(n).strip().lower() in BALL_NAMES}
    print(f"[roboflow] classes {names} -> keeping {[names[i] for i in keep]} as 'ball'")
    if not keep:
        print("[roboflow] no ball class found, nothing added")
        return 0

    added = 0
    for src_split, dst_split in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "val")):
        img_dir = rf_dir / src_split / "images"
        if not img_dir.exists():
            continue
        imgs = sorted(i for i in img_dir.iterdir() if i.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if max_per_split and len(imgs) > max_per_split:
            imgs = random.Random(seed).sample(imgs, max_per_split)
        for img in imgs:
            lab = rf_dir / src_split / "labels" / (img.stem + ".txt")
            lines = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 5 and int(float(parts[0])) in keep:
                        lines.append("0 " + " ".join(parts[1:]) + "\n")
                    elif len(parts) > 5 and int(float(parts[0])) in keep:
                        # polygon label -> bounding box
                        xs, ys = list(map(float, parts[1::2])), list(map(float, parts[2::2]))
                        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                        lines.append(f"0 {cx:.6f} {cy:.6f} {max(xs) - min(xs):.6f} {max(ys) - min(ys):.6f}\n")
            name = f"{prefix}_{img.stem}"
            shutil.copy(img, out_dir / "images" / dst_split / (name + img.suffix.lower()))
            (out_dir / "labels" / dst_split / f"{name}.txt").write_text("".join(lines))
            added += 1
    print(f"[roboflow] added {added} images from {rf_dir}")
    return added


def write_yaml(out_dir) -> Path:
    out_dir = Path(out_dir).resolve()
    y = out_dir / "data.yaml"
    y.write_text(f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\n"
                 f"test: images/test\nnames:\n  0: {CLASS_NAME}\n")
    return y


def preview(out_dir, split="train", n=8, out_path=None):
    """Grid of crops around each label box, to eyeball that the labels sit on the ball."""
    out_dir = Path(out_dir)
    imgs = [p for p in sorted((out_dir / "images" / split).glob("*.jpg"))
            if "_r" not in p.stem[-3:] and (out_dir / "labels" / split / (p.stem + ".txt")).read_text().strip()]
    imgs = imgs[:: max(1, len(imgs) // n)][:n]
    tiles = []
    for img_path in imgs:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        lab = (out_dir / "labels" / split / (img_path.stem + ".txt")).read_text().split()
        cx, cy, bw, bh = float(lab[1]) * w, float(lab[2]) * h, float(lab[3]) * w, float(lab[4]) * h
        x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
        cv2.rectangle(img, (x0, y0), (int(x0 + bw), int(y0 + bh)), (0, 255, 0), 1)
        r = 60
        X, Y = int(np.clip(cx - r, 0, w - 2 * r)), int(np.clip(cy - r, 0, h - 2 * r))
        tile = cv2.resize(img[Y:Y + 2 * r, X:X + 2 * r], (180, 180), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, img_path.stem[-14:], (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return None
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    if out_path:
        cv2.imwrite(str(out_path), grid)
    return grid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build a YOLO ball dataset from click annotations.")
    ap.add_argument("--clips", default="data/clips")
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--out", default="datasets/ball")
    ap.add_argument("--test-clips", nargs="*", default=[], help="clip ids kept out of training")
    a = ap.parse_args()
    if Path(a.out).exists():
        shutil.rmtree(a.out)
    c = build_from_clicks(a.clips, a.annotations, a.out, a.test_clips)
    print("[dataset] counts:", c, "| yaml:", write_yaml(a.out))
