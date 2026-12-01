"""How fast does it run on a laptop CPU? PyTorch vs ONNX Runtime, full vs reduced input size.
This is the number that decides whether it can run live on a Raspberry Pi or a city vehicle."""
import json
import platform
import shutil
import time
import numpy as np
from .config import BEST_MODEL, IMGSZ, MODELS, RESULTS, setup_ultralytics
from .gallery import val_images


def time_model(model, images, imgsz, warmup=3):
    for p in images[:warmup]:
        model.predict(str(p), imgsz=imgsz, verbose=False)
    ms = []
    for p in images:
        t = time.perf_counter()
        model.predict(str(p), imgsz=imgsz, verbose=False)
        ms.append((time.perf_counter() - t) * 1000)
    return float(np.median(ms))


def run(n=30):
    setup_ultralytics()
    from ultralytics import YOLO
    imgs = val_images()[:n]
    rows = []
    rows.append(("PyTorch", IMGSZ, time_model(YOLO(str(BEST_MODEL)), imgs, IMGSZ)))
    for size in (IMGSZ, 320):
        try:
            path = YOLO(str(BEST_MODEL)).export(format="onnx", imgsz=size, simplify=False, verbose=False)
            dst = MODELS / f"pothole_{size}.onnx"
            shutil.move(path, dst)
            rows.append(("ONNX Runtime", size, time_model(YOLO(str(dst), task="segment"), imgs, size)))
        except Exception as e:  # export needs the onnx package; keep going without it
            print(f"ONNX export at {size} skipped: {e}")
    out = {"cpu": platform.processor() or platform.machine(), "images": len(imgs),
           "runs": [{"engine": e, "imgsz": s, "ms": round(ms, 1), "fps": round(1000 / ms, 1)} for e, s, ms in rows]}
    (RESULTS / "benchmark.json").write_text(json.dumps(out, indent=2))
    for r in out["runs"]:
        print(f"{r['engine']:>13} @ {r['imgsz']}px: {r['ms']} ms/frame ({r['fps']} FPS)")
    return out


if __name__ == "__main__":
    run()
