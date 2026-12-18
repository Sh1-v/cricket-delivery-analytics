# Notebooks

| Notebook | What it does | Where to run |
|---|---|---|
| `02_train_ball_detector.ipynb` | Trains `ball_v1`: YOLO on public Roboflow cricket-ball images, then applies it to our clips | Google Colab (free T4 GPU) |
| `03_finetune_on_my_clips.ipynb` | Fine-tunes from `ball_v1` on frames from our own labelled clips (`ball_v2`) | Google Colab |
| `04_train_v2_colab.ipynb` | Runs `src/train_v2.py` on Colab using `colab_upload.zip` from `12_make_colab_zip.bat` (`ball_v3`) | Google Colab |
| `04_bounce_feasibility.ipynb` | Early feasibility study: bounce from hand-clicked ball positions, plus a test on simulated deliveries | Laptop (`5_open_notebook.bat`) |

Training needs a Roboflow API key (Colab secret `ROBOFLOW_API_KEY`). Copy the resulting `ball_vN_best.pt` into `weights/`.
