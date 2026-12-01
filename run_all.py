"""One command for the whole project: 311 context -> train -> evaluate -> examples -> speed -> video -> report."""
import argparse
import os
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")   # polars CPU check fails under x64 emulation on ARM laptops
import time
import webbrowser
from src.config import BEST_MODEL, EPOCHS


def step(name, fn, *a, **k):
    print(f"\n=== {name} ===")
    t = time.time()
    out = fn(*a, **k)
    print(f"({time.time() - t:.0f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--retrain", action="store_true", help="train again even if a model exists")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()

    from src import data, potholes_311, train, evaluate, gallery, benchmark, detect_video, build_report
    step("1/7 Detroit 311 pothole analysis + dataset download", lambda: (potholes_311.main(), data.prepare()))
    stamp = BEST_MODEL.parent / "trained_on.txt"
    stale = not stamp.exists() or stamp.read_text().strip() != data.DATA_VERSION
    if a.retrain or not BEST_MODEL.exists() or stale:
        if stale and BEST_MODEL.exists():
            print("\nThe saved model was trained on an older data split - retraining from scratch.")
        step(f"2/7 Training YOLO11n-seg for {a.epochs} epochs (the long step)", train.train,
             epochs=a.epochs, fresh=a.retrain or stale)
    else:
        print("\n=== 2/7 Trained model found - skipping training (use --retrain to train again) ===")
    step("3/7 Evaluating on held-out images", evaluate.evaluate)
    step("4/7 Saving example detections", gallery.run)
    step("5/7 Speed benchmark", benchmark.run)
    step("6/7 Video detection", detect_video.run)
    path = step("7/7 Building the project page", build_report.build)
    if not a.no_open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        open("error_log.txt", "w", encoding="utf-8").write(traceback.format_exc())
        raise SystemExit(1)
