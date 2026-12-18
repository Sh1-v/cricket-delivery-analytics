"""
src/train_v2.py
---------------
Fine-tune our ball detector on frames from our own clips, on this computer (no Colab).

    python src/train_v2.py                      (or double-click 11_train_model.bat)
    python src/train_v2.py --epochs 20 --test clip_002 clip_005
    python src/train_v2.py --name ball_v3          (also uses data/downloads/roboflow_*)

What it does
1. Builds a small dataset from every clip where the ball was labelled
   (data/annotations/*.json, "ball" + "ball_after_contact"), with a few run-up frames as
   "no ball" examples. Clips named in --test are kept OUT of training.
   Any Roboflow dataset unzipped (YOLOv8 format) into data/downloads/roboflow_<name>/ is added
   too: only its "ball" boxes are kept; its images without a ball become "no ball" examples.
2. Starts from weights/ball_v1_best.pt and trains a little more on the CPU, with the
   first layers frozen so it keeps what it learned from the public images.
3. Saves weights/<name>_best.pt (the dashboard then uses the newest version automatically).
4. Compares every saved model version on the test clips (never trained on) and on the training
   clips (seen, only a sanity check), and saves the table to
   data/output/results/finetune_<name>.csv.

Runs on a GPU when there is one (Google Colab: a few minutes), otherwise on the CPU
(a laptop: roughly 20-60 minutes).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_dataset as D  # noqa: E402
import ball_track as T  # noqa: E402
import bounce as B  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLIPS, ANNS = ROOT / "data" / "clips", ROOT / "data" / "annotations"
OUT = ROOT / "data" / "output"
V1 = ROOT / "weights" / "ball_v1_best.pt"


def device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def evaluate(models: dict, clip_ids: list, label: str) -> list:
    from ultralytics import YOLO
    rows = []
    for name, path in models.items():
        m = YOLO(str(path))
        for cid in clip_ids:
            ann = B.load_annotation(ANNS / f"{cid}.json")
            dets = T.detect_video(m, CLIPS / ann.get("video", f"{cid}.mp4"), conf=0.05, imgsz=640,
                                  ball_class=0, device=device())
            track = T.track_ball(dets)
            c = T.compare_to_clicks(T.flight_segment(track, ann["ball"]), ann["ball"])
            row = {"set": label, "model": name, "clip": cid, "ball found": f"{c['found']}/{c['clicked_frames']}",
                   "found %": round(100 * c["found_rate"]), "error (px)": round(c["mean_error_px"], 1)}
            for key, ball in (("manual", ann["ball"]), ("auto", track)):
                try:
                    r = B.analyse_clip(dict(ann, ball=ball))
                    row[f"bounce {key} (m)"] = round(r["distance_from_stumps_m"], 2)
                    row[f"class {key}"] = r["length_class"]
                except B.FullToss:
                    row[f"class {key}"] = "full toss"
                except Exception as e:
                    row[f"class {key}"] = f"failed: {str(e)[:40]}"
            rows.append(row)
            print(f"  {name:8s} {cid}: found {row['ball found']}, auto {row.get('bounce auto (m)', '-')} m "
                  f"({row['class auto']}), clicks {row.get('bounce manual (m)', '-')} m ({row['class manual']})")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--test", nargs="*", default=["clip_002", "clip_005"], help="clips kept out of training")
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--negatives", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true", help="skip training, just compare the models")
    ap.add_argument("--name", default="ball_v2", help="name of the new model, e.g. ball_v3")
    ap.add_argument("--no-roboflow", action="store_true", help="don't add data/downloads/roboflow_* datasets")
    a = ap.parse_args()

    from ultralytics import YOLO
    labelled = [p.stem for p in sorted(ANNS.glob("*.json"))
                if B.load_annotation(p)["ball"] and (CLIPS / f"{p.stem}.mp4").exists()]
    test = [c for c in a.test if c in labelled]
    train = [c for c in labelled if c not in test]
    print("Labelled clips:", labelled)
    print("Train on:", train, "| test on (never trained on):", test)
    if not train:
        sys.exit("No labelled clips to train on. Label the ball with 4_label_clip.bat first.")

    new_w = ROOT / "weights" / f"{a.name}_best.pt"
    if not a.eval_only:
        ds = OUT / "datasets" / a.name
        if ds.exists():
            shutil.rmtree(ds)
        counts = D.build_from_clicks(CLIPS, ANNS, ds, test_clips=test, val_fraction=0.2,
                                     repeat=a.repeat, negatives=a.negatives)
        print("Images per split from our clips:", counts)
        if not a.no_roboflow:
            for rf in sorted((ROOT / "data" / "downloads").glob("roboflow_*")):
                if (rf / "data.yaml").exists():
                    D.merge_roboflow(rf, ds, prefix=rf.name[9:21] or "rf")
        data_yaml = D.write_yaml(ds)
        t0 = time.time()
        dev = device()
        print("Training on", "GPU" if dev == 0 else "CPU")
        YOLO(str(V1)).train(
            data=str(data_yaml), epochs=a.epochs, imgsz=640, batch=a.batch, device=dev,
            workers=2 if dev == 0 else 0,
            lr0=0.002, warmup_epochs=1, close_mosaic=5, freeze=10, patience=10, amp=False,
            project=str(OUT / "runs"), name=a.name, exist_ok=True, single_cls=True,
            plots=False, verbose=False,
        )
        best = OUT / "runs" / a.name / "weights" / "best.pt"
        shutil.copy(best, new_w)
        print(f"Training took {(time.time() - t0) / 60:.0f} min. Saved {new_w}")

    import pandas as pd
    models = {p.stem.replace("_best", ""): p for p in sorted((ROOT / "weights").glob("ball_v*_best.pt"))}
    print("\nTest clips (never trained on):")
    rows = evaluate(models, test, "test (never trained on)")
    print("\nTraining clips (seen in training, sanity check only):")
    rows += evaluate(models, train, "train (seen)")
    df = pd.DataFrame(rows)
    out = OUT / "results" / f"finetune_{a.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("\n" + df.to_string(index=False))
    print("\nSaved", out)


if __name__ == "__main__":
    main()
