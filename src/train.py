"""Fine-tune a YOLO11 segmentation model to find potholes."""
import argparse
import shutil
import pandas as pd
from .config import MODELS, BASE_MODEL, BEST_MODEL, DATA_YAML, EPOCHS, IMGSZ, RESULTS, RUNS, setup_ultralytics


def total_minutes(times) -> float:
    """Total training minutes from Ultralytics' per-epoch 'time' column, which restarts at 0 after a resume."""
    total, prev = 0.0, 0.0
    for t in times:
        t = float(t)
        if t < prev:          # the clock reset because training was resumed
            total += prev
        prev = t
    return (total + prev) / 60


def train(epochs=EPOCHS, imgsz=IMGSZ, batch=8, workers=2, device="cpu", fresh=False):
    setup_ultralytics()
    from ultralytics import YOLO
    run = RUNS / "pothole"
    last = run / "weights" / "last.pt"
    if fresh and run.exists():
        shutil.rmtree(run)
    if last.exists():
        # an earlier run was interrupted (laptop slept, window closed...): pick up where it stopped
        print(f"Resuming the interrupted training run from {last}")
        YOLO(str(last)).train(resume=True)
    else:
        model = YOLO(BASE_MODEL)                  # starts from COCO-pretrained weights (transfer learning)
        model.train(data=DATA_YAML, epochs=epochs, imgsz=imgsz, batch=batch, workers=workers,
                    device=device, project=str(RUNS), name="pothole", exist_ok=True,
                    seed=0, deterministic=True, patience=12, plots=True, verbose=False)
    shutil.copy(run / "weights" / "best.pt", BEST_MODEL)
    from .data import DATA_VERSION
    (MODELS / "trained_on.txt").write_text(DATA_VERSION)
    shutil.copy(run / "results.csv", RESULTS / "training_curve.csv")
    curve = pd.read_csv(run / "results.csv")
    curve.columns = [c.strip() for c in curve.columns]
    minutes = total_minutes(curve["time"]) if "time" in curve else 0.0
    (RESULTS / "training_time.txt").write_text(f"{minutes:.1f}")
    print(f"Training finished in {minutes:.0f} min -> {BEST_MODEL}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    train(a.epochs, a.imgsz, a.batch, device=a.device)
