"""
src/clips.py
------------
Download broadcast videos and cut out one delivery per clip.

    python src/clips.py                 (all rows in data/clips.csv)
    python src/clips.py --clip-id clip_001

data/clips.csv columns:
    clip_id      name for the clip, e.g. clip_001 (becomes data/clips/clip_001.mp4)
    source_url   YouTube link
    start, end   where the delivery is in the video, in SECONDS (e.g. 83.5)
                 or HH:MM:SS.xxx. Start just before the bowler releases the ball,
                 end just after the ball reaches the batter.
    fps          leave EMPTY to keep the video's real frame rate (recommended)
    true_length  your label, ideally copied from the broadcast's pitch map graphic

Tip: edit clips.csv in Notepad, not Excel (Excel can change the time values).

Why re-encode when trimming? Cutting without re-encoding can only cut at keyframes,
which can be seconds off. A delivery lasts under a second, so we re-encode
(-c:v libx264) to cut at the exact frame.
"""

import os
import shutil
import hashlib
import argparse
import subprocess
from pathlib import Path

import pandas as pd

try:
    import yt_dlp
except ImportError:
    yt_dlp = None


def find_ffmpeg() -> str:
    """Use ffmpeg from the system if installed, otherwise the copy bundled by imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise EnvironmentError("ffmpeg not found. Run: pip install imageio-ffmpeg")


def download_youtube_video(url: str, output_path: str) -> str:
    """Download the video stream only (no audio), up to 1080p."""
    output_path = str(Path(output_path).resolve())
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"[clips] Already downloaded: {output_path}")
        return output_path

    print(f"[clips] Downloading (max 1080p, video only): {url}")
    fmt = "bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/best[height<=1080]/best"
    if yt_dlp is not None:
        with yt_dlp.YoutubeDL({"format": fmt, "outtmpl": output_path}) as ydl:
            ydl.download([url])
    else:
        subprocess.run(["yt-dlp", "-f", fmt, "-o", output_path, url], check=True)
    return output_path


def trim_clip(input_video_path, output_clip_path, start_time, end_time, fps=None) -> str:
    """
    Cut one delivery out of the source video, frame-accurately.

    fps: leave as None to keep the original frame rate. Forcing a different rate
    makes ffmpeg duplicate or drop frames, which distorts the ball's motion.
    """
    output_clip_path = str(Path(output_clip_path).resolve())
    os.makedirs(os.path.dirname(output_clip_path), exist_ok=True)
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error",
           "-ss", str(start_time), "-to", str(end_time), "-i", str(input_video_path),
           "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-an"]
    if fps:
        cmd.extend(["-r", str(fps)])
    cmd.append(output_clip_path)
    print(f"[clips] Trimming {start_time} -> {end_time}  =>  {output_clip_path}")
    subprocess.run(cmd, check=True)
    return output_clip_path


COLUMNS = ["clip_id", "source_url", "start", "end", "fps", "true_length"]


def read_clips_csv(csv_file: Path) -> pd.DataFrame:
    """
    Read clips.csv forgivingly: copes with spaces after commas, a missing or retyped
    header line, files saved by Excel (semicolons or tabs), and Notepad's UTF-8 marker.
    """
    text = csv_file.read_text(encoding="utf-8-sig", errors="replace")
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return pd.DataFrame(columns=COLUMNS)
    first = lines[0]
    sep = ";" if first.count(";") > first.count(",") else ("\t" if "\t" in first and "," not in first else ",")

    rows = []
    for l in lines:
        parts = [p.strip().strip('"').strip() for p in l.split(sep)]
        is_header = (parts[0].lower().replace(" ", "_") == "clip_id"
                     and not (len(parts) > 1 and parts[1].lower().startswith("http")))
        if is_header:
            continue  # header line (however it was typed)
        if parts[0].lower().replace(" ", "_") == "clip_id":
            parts[0] = f"clip_{len(rows) + 1:03d}"  # a data row named "clip_id": give it a real name
        parts = (parts + [""] * len(COLUMNS))[:len(COLUMNS)]
        rows.append(parts)
    df = pd.DataFrame(rows, columns=COLUMNS).replace("", None)
    return df


def process_clips_from_csv(csv_path="data/clips.csv", downloads_dir="data/downloads",
                           clips_dir="data/clips", target_clip_id=None) -> None:
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Clips list not found at {csv_path}")

    df = read_clips_csv(csv_file)
    print(f"[clips] Read {len(df)} row(s) from {csv_path}:")
    for _, r in df.iterrows():
        print(f"   {r['clip_id']} | {r['source_url']} | start {r['start']} | end {r['end']} | {r['true_length']}")
    bad = df[df["source_url"].isna() | ~df["source_url"].fillna("").str.startswith("http")
             | df["start"].isna() | df["end"].isna()]
    for _, r in bad.iterrows():
        print(f"[clips] Skipping {r['clip_id']}: needs a link starting with http, a start and an end.")
    df = df.drop(bad.index)
    if target_clip_id:
        df = df[df["clip_id"] == target_clip_id]
    if df.empty:
        print("[clips] No clips listed in clips.csv yet. Add a row per delivery first.")
        return

    ok = 0
    for _, row in df.iterrows():
        clip_id = row["clip_id"].strip()
        url = row["source_url"].strip()
        fps_val = row.get("fps")
        fps = float(fps_val) if isinstance(fps_val, str) and fps_val.strip() else None
        print(f"\n--- {clip_id} ---")

        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
        source = os.path.join(downloads_dir, f"source_{url_hash}.mp4")
        try:
            download_youtube_video(url, source)
            trim_clip(source, os.path.join(clips_dir, f"{clip_id}.mp4"),
                      row["start"].strip(), row["end"].strip(), fps)
            ok += 1
        except Exception as e:
            print(f"[clips] FAILED for {clip_id}: {e}")
    print(f"\n[clips] Done: {ok} of {len(df)} clips saved in {clips_dir}")


def main():
    ap = argparse.ArgumentParser(description="Download and trim cricket deliveries.")
    ap.add_argument("--csv", default="data/clips.csv")
    ap.add_argument("--downloads-dir", default="data/downloads")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--clip-id", default=None, help="process only this clip_id")
    a = ap.parse_args()
    process_clips_from_csv(a.csv, a.downloads_dir, a.clips_dir, a.clip_id)


if __name__ == "__main__":
    main()
