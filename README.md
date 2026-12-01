# Pothole Vision

**A computer vision model that outlines potholes in road images and video, rates each one by size, and counts each pothole once as the camera drives past.**

The idea came from Detroit's own 311 data (see my [detroit-311-dashboard](https://github.com/moetohfe/detroit-311-dashboard) project). The city marks pothole reports closed in a **median of 2.1 days**, but all **29,531** reports since 2014 depended on a resident noticing the pothole and filing it. Reports also bunch up from February to April, when freeze and thaw crack the pavement. Repair is not the slow part; finding the potholes is. A camera on a vehicle that already drives every street could find them automatically.

## What it does

| Step | What I built | Tools |
|---|---|---|
| Data | Downloads a public pothole segmentation dataset and converts COCO polygons to YOLO labels when needed | `src/data.py` |
| Model | Fine-tunes **YOLO11n-seg** (pretrained on COCO) to outline potholes, using transfer learning | Ultralytics, PyTorch |
| Evaluation | Scores precision, recall and mAP on held-out images, saves the best detections **and the failure cases** | `src/evaluate.py`, `src/gallery.py` |
| Severity | Measures each outline's area as a share of the frame: minor < 0.5%, moderate 0.5–2%, severe > 2% | `src/severity.py` (unit tested) |
| Video | Tracks every pothole with **ByteTrack** so each one is counted once; a pothole must appear in 3+ frames to count | `src/detect_video.py` |
| Speed | Exports to **ONNX** and times PyTorch vs ONNX Runtime at two input sizes on a laptop CPU | `src/benchmark.py` |
| Context | Analyzes 29,531 Detroit 311 pothole reports: seasonality, close times, repeat addresses, hotspots | `src/potholes_311.py` |
| Write-up | Builds a self-contained case-study page from the result files; nothing is typed in by hand | `src/build_report.py` |
| Demo | Streamlit app: upload a photo or video and see the detections | `app.py` |

## Results

Scored on **53 test photos (111 potholes)** whose source photos never appear in training:

| Metric | Outline (mask) | Box |
|---|---|---|
| Precision | 0.564 | 0.504 |
| Recall | 0.441 | 0.531 |
| mAP50 | **0.472** | 0.480 |
| mAP50-95 | 0.212 | 0.242 |

**Data leakage caught and fixed.** The public dataset's own test split had **143 of 157** test photos with a copy of the same picture in training. Scored that way, the same setup reports a mask mAP50 of **0.83**, which is inflated. `src/data.py` groups every copy by its original photo and splits by group (211 source photos for training, 53 for testing), so every number above is leak-free.

**Speed on a laptop CPU (Qualcomm Snapdragon, no GPU):** PyTorch 7.6 FPS at 512px, ONNX Runtime 10.3 FPS at 512px and **20.5 FPS at 320px**. Training took about 105 minutes.

## Run it

Windows: double-click **`run_project.bat`**. It creates a virtual environment, installs the packages, runs the tests, then:

1. analyzes the Detroit 311 pothole reports and downloads the dataset
2. trains the model (about 2 hours on a laptop CPU; skipped if `models/pothole_best.pt` already exists)
3. evaluates it, saves example detections and runs the speed benchmark
4. processes any road videos you put in `videos/`
5. builds `reports/pothole_story.html` and opens it

Live demo: double-click **`start_demo.bat`**.

Or from a terminal:

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --epochs 30        # --retrain to train again
python -m src.detect_video --source my_drive.mp4
streamlit run app.py
pytest -q
```

## Project layout

```
src/           data, training, evaluation, severity, tracking, benchmark, 311 analysis, report builder
templates/     the case-study page template
tests/         unit tests for the severity math and the 311 analysis
results/       metrics, learning curve, benchmark and example detections (generated)
reports/       the finished project page (generated)
videos/        put your own road videos here
```

## Honest limitations

- Severity is based on **relative size in the frame**, not real-world size. Measuring in centimeters would need camera calibration or a depth sensor.
- The training photos come from public web images, not Michigan roads, and the test set is small (53 photos), so the scores carry some noise. The failure cases on the project page show where more data would help most: busy roads with many small potholes, and images with text on top.
- Results were measured on a laptop CPU with no GPU. A GPU would train much faster and allow a larger model.

## Data credits

- Pothole images: public pothole segmentation datasets (Ultralytics pothole-seg, or the Roboflow `pothole-segmentation` set mirrored on Hugging Face, CC BY 4.0).
- Detroit 311 data: City of Detroit Open Data Portal (Improve Detroit issues).

Built by **Mohammad Tohfe**, Data Science, University of Michigan–Dearborn.


