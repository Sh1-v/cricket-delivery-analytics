# Cricket Delivery Analytics

Measure where a cricket ball pitches, and classify the delivery's length, from **one ordinary broadcast camera** using only free, open-source tools.

Capstone project, Artificial Intelligence and Data Analytics, Saskatchewan Polytechnic (Fall 2026).
Team: **Shiv Patel, Varinderpal Singh, Diya Bhakta**. Supervisor: Dr. Abu Hena Al Muktadir.

## What it does

Ball-tracking systems seen on TV use several calibrated high-speed cameras, so clubs, coaches and students can't use them. This project takes a normal end-on broadcast clip (filmed from behind the bowler) and:

1. **Finds the ball** in every frame with a fine-tuned YOLO detector (`ball_v3`), tracks it, and fills short gaps where the detector loses it.
2. **Finds the bounce** as the sharp corner in the ball's path.
3. **Undoes camera zoom and pan** by chaining frame-to-frame homographies (ORB features + RANSAC).
4. **Maps the bounce onto a top-down pitch** with a homography from the crease lines (found automatically, or marked by hand).
5. **Classifies the length** by distance from the batter's stumps: yorker (< 3.0 m), full (3.0–5.5 m), good length (5.5–7.5 m), short (≥ 7.5 m).
6. Shows everything in a **Streamlit dashboard**: per-delivery result and video, all deliveries, a bowler spell report (PDF), an accuracy table, splitting long videos into deliveries, and adding a new delivery by uploading an .mp4.

## Results

On 6 World Cup deliveries that no model was trained on, compared with hand-marked bounce points:

| | Median error | Worst error | Length class correct |
|---|---|---|---|
| ball_v3 with camera correction | 0.10 m | 0.23 m | 6 / 6 |
| ball_v3 without camera correction | 9.9 m | – | 0 / 6 |

Camera-motion correction is the key step. The test set is small and the labels were marked by eye, so these numbers show the method is feasible; they are not a final accuracy figure. All three model versions (v1, v2, v3) are in `weights/`; the dashboard uses the newest.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | The pipeline: `pipeline.py` (end to end), `ball_track.py`, `gap_fill.py`, `bounce.py`, `camera_motion.py`, `crease_detect.py`, `deliveries.py`, `accuracy_study.py`, `spell_report.py`, `train_v2.py`, `clips.py`, `click_tool.py` |
| `app/` | Streamlit dashboard (`app.py`, `theme.py`) |
| `notebooks/` | Colab training notebooks and the bounce feasibility notebook |
| `weights/` | Trained ball detectors `ball_v1_best.pt`, `ball_v2_best.pt`, `ball_v3_best.pt` (about 5 MB each) |
| `data/clips.csv` | List of source videos (YouTube link, start, end) |
| `data/annotations/` | Hand labels: ball positions and crease points per clip; `truth/` holds the 6 test deliveries |
| `data/practice/` | A computer-generated practice clip with a known answer |
| `docs/sample_reports/` | Example bowler spell reports made by the dashboard |
| `demo_page/` | A static page showing saved results, used for the recorded demo |
| `*.bat` | One-click shortcuts for Windows (numbered in the order you use them) |

## Setup

Requires **Python 3.10+** (developed on 3.13). On Windows, double-click `1_setup.bat`: it creates `.venv` and installs everything. On any system:

```bash
git clone https://github.com/Sh1-v/cricket-delivery-analytics.git
cd cricket-delivery-analytics
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run of YOLO downloads PyTorch (a few hundred MB).

## Getting the data

Videos and image datasets are **not** stored in this repository: they are large, and broadcast footage belongs to its owners. Download them yourself as follows.

**1. Broadcast clips (for analysis and testing).**
Each row of `data/clips.csv` is one source video: `clip_id, source_url, start, end, fps, true_length` (times in seconds). Download and trim them with:

```bash
python src/clips.py            # Windows: 3_download_clips.bat
```

Clips are saved to `data/clips/<clip_id>.mp4`. To use your own video, add a row to `clips.csv`, or upload an .mp4 in the dashboard's **Add a delivery** tab. A long video (an over or a highlights package) can be split into one clip per delivery in the **Long videos** tab or with `python src/deliveries.py data/clips/<clip>.mp4`.

The hand labels in `data/annotations/` match these clip names, so once the clips are downloaded the accuracy study can be re-run.

**2. Training images (only needed to retrain the detector).**
The detector was trained on public datasets from Roboflow Universe (free account needed):

- "Cricket Dataset": workspace `cricket-ball-tracking-dataset`, project `cricket-dataset-z2wkt`, version 1 (used for `ball_v1`)
- "cricket-vids" (CC BY 4.0), used as extra data for `ball_v3`

Copy `.env.example` to `.env` and add your Roboflow API key. In Colab, add it as a secret named `ROBOFLOW_API_KEY` instead. Never commit `.env`.

## How to run

| Task | Command | Windows shortcut |
|---|---|---|
| Dashboard | `streamlit run app/app.py` (opens http://localhost:8501) | `10_dashboard.bat` |
| One clip from the command line | `python src/pipeline.py --clip clip_001` | |
| Accuracy table for all labelled clips | `python src/pipeline.py --all` | |
| Accuracy study (6 test deliveries) | `python src/accuracy_study.py` | `13_accuracy_study.bat` |
| Label a clip by hand (click ball and crease) | `python src/click_tool.py --clip data/clips/clip_001.mp4` | `4_label_clip.bat` |
| Practice labelling on the synthetic clip | | `2_practice.bat` |

**Retraining the ball detector**

- `notebooks/02_train_ball_detector.ipynb` trains `ball_v1` from scratch on the Roboflow images (Google Colab, free T4 GPU: 40 epochs, image size 640, single class). Open it in Colab and choose Runtime → Run all.
- `src/train_v2.py --name ball_v3` fine-tunes from `ball_v1` on frames from your own labelled clips, plus any Roboflow dataset unzipped into `data/downloads/roboflow_<name>/`. It runs on a laptop CPU (20–60 min) or on Colab with `notebooks/04_train_v2_colab.ipynb` (run `12_make_colab_zip.bat` first to package the project).

New weights are saved as `weights/<name>_best.pt`, and the dashboard picks up the newest version automatically.

## Limitations

- Tested on 6 deliveries only; more labelled test data is needed for a real accuracy figure.
- The camera must look along the pitch from behind the bowler, with the crease lines visible.
- If the detector loses the ball for many frames around the bounce, the gap filler may not recover it.
- Replays filmed from the same angle can be counted as a second delivery when splitting long videos.
- Length thresholds have no official standard; ours follow published IPL ball-tracking zones (approximate).

## Tools and credits

Python, [Ultralytics YOLO](https://docs.ultralytics.com), OpenCV, NumPy, pandas, Matplotlib, Streamlit, yt-dlp, Roboflow Universe datasets, Google Colab. Built with help from AI coding assistants. Full references are in `references.md`.

Broadcast clips are used for education and research only and are not redistributed here.
