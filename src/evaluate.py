"""Score the trained model on the held-out validation images and save the numbers."""
import json
import platform
from .config import BEST_MODEL, DATA_YAML, IMGSZ, RESULTS, EPOCHS, setup_ultralytics


def evaluate(imgsz=IMGSZ):
    setup_ultralytics()
    from ultralytics import YOLO
    m = YOLO(str(BEST_MODEL)).val(data=DATA_YAML, imgsz=imgsz, split="val", device="cpu",
                                  plots=False, verbose=False)
    tt = RESULTS / "training_time.txt"
    out = {
        "box": {"precision": m.box.mp, "recall": m.box.mr, "map50": m.box.map50, "map50_95": m.box.map},
        "mask": {"precision": m.seg.mp, "recall": m.seg.mr, "map50": m.seg.map50, "map50_95": m.seg.map},
        "speed_ms": {k: round(v, 1) for k, v in m.speed.items()},
        "imgsz": imgsz,
        "model": "YOLO11n-seg",
        "train_minutes": float(tt.read_text()) if tt.exists() else None,
        "cpu": platform.processor() or platform.machine(),
    }
    for k in ("box", "mask"):
        out[k] = {a: round(float(b), 4) for a, b in out[k].items()}
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"Validation: box mAP50 {out['box']['map50']:.3f} | mask mAP50 {out['mask']['map50']:.3f} | "
          f"precision {out['box']['precision']:.3f} | recall {out['box']['recall']:.3f}")
    return out


if __name__ == "__main__":
    evaluate()
