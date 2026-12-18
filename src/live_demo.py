"""
src/live_demo.py
----------------
Live demo for presentations (run via 6_live_demo.bat):

1. Opens a real delivery in the click tool with the crease corners already loaded,
   starting a few frames before release, so you only click the ball.
2. Finds the bounce, maps it to metres, and prints the result in big letters.
3. Saves and opens the annotated video, the trajectory plot and the pitch map.

If too few ball clicks were made, it falls back to the saved clicks so the demo
still shows a result.

    python src/live_demo.py --clip clip_001
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce as B  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def to_h264(path: Path) -> Path:
    """Re-encode so Windows' video player opens it. Falls back to the original file."""
    try:
        import imageio_ffmpeg
        out = path.with_name(path.stem + "_play.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
        return out
    except Exception:
        return path


def open_file(path: Path):
    try:
        if os.name == "nt":
            os.startfile(str(path))  # Windows: open with the default app
        else:
            print("Saved:", path)
    except Exception as e:
        print(f"Could not open {path}: {e}")


def analyse_and_show(ann: dict, clip_path: Path, out_dir: Path, open_outputs=True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = B.analyse_clip(ann)
    cid = ann.get("clip_id", clip_path.stem)
    traj = out_dir / f"{cid}_trajectory.png"
    pmap = out_dir / f"{cid}_pitchmap.png"
    B.plot_trajectory(ann, res, traj)
    B.plot_pitch_map([res], pmap)
    video = to_h264(Path(B.write_annotated_video(clip_path, ann, res, out_dir / f"{cid}_bounce.mp4")))

    d = res["distance_from_stumps_m"]
    print()
    print("=" * 56)
    print(f"   BOUNCE: {d:.2f} m from the batter's stumps")
    print(f"   Line:   {res['line_offset_m']:+.2f} m from the middle stump line")
    print(f"   Bounce between frames {res['last_frame_before']} and {res['first_frame_after']}"
          f"  ({len(ann['ball'])} ball clicks)")
    print("=" * 56)
    print(f"   Files saved in {out_dir}")
    if open_outputs:
        open_file(video)
        open_file(traj)
        open_file(pmap)
    return res


def main():
    ap = argparse.ArgumentParser(description="Live bounce demo")
    ap.add_argument("--clip", default="clip_001", help="clip id in data/clips (needs saved crease points)")
    ap.add_argument("--max-height", type=int, default=860)
    a = ap.parse_args()

    clip_path = ROOT / "data" / "clips" / f"{a.clip}.mp4"
    saved_path = ROOT / "data" / "annotations" / f"{a.clip}.json"
    demo_path = ROOT / "data" / "demo" / f"{a.clip}.json"
    import time
    out_dir = ROOT / "data" / "output" / "demo" / time.strftime("run_%H%M%S")  # new folder each run
    if not clip_path.exists() or not saved_path.exists():
        print(f"Need {clip_path} and {saved_path}. Label this clip first with 4_label_clip.bat.")
        return 1

    saved = B.load_annotation(saved_path)
    start = max(0, min(saved["ball"]) - 3) if saved["ball"] else 0
    demo = {k: v for k, v in saved.items() if k != "ball"}
    demo.update(ball={}, start_frame=start)
    B.save_annotation(demo, demo_path)  # fresh demo file each run: crease points only

    print("\nLIVE DEMO: click the CENTRE of the ball in every frame from release to the batter.")
    print("Press  n  if no ball is visible,  b  to undo,  q  when done.\n")
    import click_tool
    click_tool.run(str(clip_path), str(demo_path), max_height=a.max_height)

    ann = B.load_annotation(demo_path)
    try:
        analyse_and_show(ann, clip_path, out_dir)
    except Exception as e:
        print(f"\nCould not find the bounce from the live clicks ({e}).")
        print("Showing the result from our saved clicks instead.\n")
        analyse_and_show(saved, clip_path, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
