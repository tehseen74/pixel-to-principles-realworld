# From Pixels to Principles

Learn interpretable physical laws (free fall, projectile motion) from video:
**video → OpenCV tracking → calibrated motion data → symbolic regression → held-out validation → export.**

## Run locally
Requires Python 3.10+ (tested on 3.12). No other system software is needed.
```
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Optional tests: `pip install pytest` then `python -m pytest tests/ -v` (about 1–2 minutes).

### Windows / VS Code
Open the project folder in VS Code, then use **Terminal → New Terminal** and run:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
in that terminal and activate again. Alternatively, skip activation and run
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt` followed by
`.\.venv\Scripts\python.exe -m streamlit run app.py`.

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repository and upload **all files from this project** (so `app.py` sits at the repo root).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose your repository and branch, set **Main file path** to `app.py`, then click **Deploy**.
4. Share the `*.streamlit.app` URL it gives you.

## Tracking a video
1. **Experiment Library → "Load bundled SYNTHETIC experiments"** tracks the 12 bundled videos.
2. In **Experiment Lab**, pick a video or upload your own (MP4 recommended), preview a frame, and sample the moving object’s colour. Real-world and uploaded videos open in sample mode with tighter colour tolerances; synthetic videos retain their preset workflow.
3. Click the coloured object in the displayed frame. If clicking is unavailable, enter the full-frame x/y pixel coordinates. Adjust hue, saturation and brightness tolerance independently; a grey, dim, or mixed-colour sample is flagged. Manual HSV and preset colours remain available.
4. Adjust the ROI, minimum object area, noise cleanup and maximum movement/gap settings. The tracker follows nearby detections over time to reduce switching to similarly coloured background regions. Run tracking, then inspect the detected positions over the original frame and the binary mask. Missing detections remain missing; coordinates are not interpolated.
5. Calibrate after reviewing the tracking preview, using a known reference length or direct px/m. Real-world videos require their own calibration; synthetic 40 px/m calibration is never applied to them.
6. Save the experiment. A low detection rate or any gaps require explicit confirmation; fewer than three detected positions cannot be saved.
7. **Motion Analysis → Equation Discovery → Scientific Validation**. Discovery requires at least 4 saved experiments. Choose **Both**, **Synthetic only**, or **Real-world / uploaded only** explicitly; the selection is shown in the experiment list and no source is silently substituted.

## Notes
- Videos: browsers only play H.264. Any other codec is converted automatically with ffmpeg (bundled via `imageio-ffmpeg`) and cached in `workspace/video_cache/`.
- User data is stored in `workspace/`. On Streamlit Community Cloud this storage is temporary and resets when the app restarts or sleeps.
- Equation discovery runs a genetic-programming search on CPU; the "Quick" preset takes a few minutes, and longer on the free Cloud tier.
- Limitations: colour-based tracking works best when the object contrasts with its background; lighting shifts, heavy occlusion, and similarly coloured objects can still cause misses. Use the preview, ROI and continuity controls to assess tracking quality. No lens/perspective correction or drag model is applied. See the Methodology page.


## Real-world video dataset (free fall + projectile)

A small real-world sample can be downloaded separately from the public
[Morpheus Real-World Physics Videos dataset](https://huggingface.co/datasets/physics-from-video/morpheus-real-world).
The project includes a downloader for four free-fall clips and four projectile-motion
clips (30 FPS):

```bash
python scripts/download_real_world_dataset.py
```

Then open **Experiment Lab** and select a downloaded real-world sample. The clips
are kept under `data/real_world/` and remain separate from `data/synthetic/`.

**Calibration note:** the source videos do not provide the metric pixel-to-metre
calibration required by this app. For each clip, click the object's colour in a
preview frame (or use the coordinate fallback), adjust the ROI and tracking
settings if necessary, inspect the trajectory and binary mask, then calibrate
against a known reference length or enter px/m directly. Do not reuse the
synthetic dataset's 40 px/m calibration for real footage.

The source dataset lists an MIT licence. Retain attribution to the Morpheus
dataset when redistributing the sample videos.
