"""Project paths and default settings, kept in one place."""
import os
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
GALLERY = RESULTS / "gallery"
VIDEO_OUT = RESULTS / "video"
MODELS = ROOT / "models"
VIDEOS = ROOT / "videos"
REPORTS = ROOT / "reports"
TEMPLATES = ROOT / "templates"

# Pothole segmentation dataset, downloaded and described by src/data.py
DATA_YAML = str(ROOT / "datasets" / "pothole.yaml")
BASE_MODEL = "yolo11n-seg.pt"          # smallest YOLO11 segmentation model: fast enough for a Raspberry Pi
BEST_MODEL = MODELS / "pothole_best.pt"
IMGSZ = 512
EPOCHS = 30
CONF = 0.25

# Severity = share of the frame a pothole covers (relative size, no camera calibration)
SEVERITY_THRESHOLDS = (0.005, 0.02)     # <0.5% minor, 0.5-2% moderate, >2% severe

# Detroit 311 data produced by the sibling detroit-311-dashboard project
DETROIT_CSV = ROOT.parent / "detroit-311-dashboard" / "data" / "processed" / "issues_clean.csv"

for p in (RESULTS, GALLERY, VIDEO_OUT, MODELS, VIDEOS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)


def setup_ultralytics():
    """Turn off Ultralytics usage analytics; runs are saved inside this project (see train.py)."""
    from ultralytics import settings
    settings.update({"sync": False})
