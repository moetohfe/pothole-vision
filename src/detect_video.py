"""Find and count potholes in road video. Each pothole gets a tracking ID so it is counted once,
not once per frame. Put .mp4/.mov files in the videos/ folder or pass --source."""
import argparse
import json
import time
from pathlib import Path
import cv2
import pandas as pd
from .config import BEST_MODEL, CONF, IMGSZ, RESULTS, VIDEO_OUT, VIDEOS, setup_ultralytics
from .draw import draw
from .severity import area_fraction, severity

EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def open_writer(path: Path, fps, size):
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError("could not open a video writer")


def process(src: Path, model, max_width=960, every=1):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path = VIDEO_OUT / f"{src.stem}_detected.mp4"
    writer, tracks, i, t0 = None, {}, 0, time.time()
    best_frame, best_n = None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % every:
            continue
        s = max_width / frame.shape[1]
        if s < 1:
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        r = model.track(frame, imgsz=IMGSZ, conf=CONF, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        polys = [] if r.masks is None else list(r.masks.xy)
        confs = [] if r.boxes is None else r.boxes.conf.tolist()
        ids = [] if (r.boxes is None or r.boxes.id is None) else r.boxes.id.int().tolist()
        fracs = [area_fraction(p, h, w) for p in polys]
        sevs = [severity(f) for f in fracs]
        for tid, f, c in zip(ids, fracs, confs):
            t = tracks.setdefault(tid, {"id": tid, "first_frame": i, "frames": 0, "max_frac": 0, "max_conf": 0})
            t["frames"] += 1
            t["max_frac"] = max(t["max_frac"], f)
            t["max_conf"] = max(t["max_conf"], c)
            t["last_frame"] = i
        confirmed = sum(1 for t in tracks.values() if t["frames"] >= 3)
        hud = f"potholes found: {confirmed}   {i / max(time.time() - t0, 1e-6):.1f} fps"
        vis = draw(frame, polys, confs, sevs, hud=hud)
        if writer is None:
            writer = open_writer(out_path, fps / every, (w, h))
        writer.write(vis)
        if len(polys) > best_n:
            best_n, best_frame = len(polys), vis
    cap.release()
    if writer:
        writer.release()
    # a pothole must be seen in 3+ frames to count, which filters one-frame flickers
    rows = [dict(t, severity=severity(t["max_frac"]), seconds=round(t["first_frame"] / fps, 1))
            for t in tracks.values() if t["frames"] >= 3]
    pd.DataFrame(rows).to_csv(VIDEO_OUT / f"{src.stem}_potholes.csv", index=False)
    if best_frame is not None:
        cv2.imwrite(str(VIDEO_OUT / f"{src.stem}_frame.jpg"), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    secs = time.time() - t0
    summary = {"video": src.name, "frames": i, "seconds_of_video": round(i / fps, 1),
               "processing_fps": round(i / every / max(secs, 1e-6), 1), "unique_potholes": len(rows),
               "severity": {s: sum(1 for r in rows if r["severity"] == s) for s in ("minor", "moderate", "severe")}}
    print(f"{src.name}: {summary['unique_potholes']} unique potholes in {summary['seconds_of_video']}s of video")
    return summary


def run(sources=None):
    setup_ultralytics()
    from ultralytics import YOLO
    sources = sources or sorted(p for p in VIDEOS.iterdir() if p.suffix.lower() in EXTS)
    if not sources:
        print("No videos in the videos/ folder yet - skipping video detection.")
        return []
    out = []
    for s in sources:
        model = YOLO(str(BEST_MODEL))      # fresh tracker per video
        out.append(process(Path(s), model))
    (RESULTS / "videos.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="*")
    a = ap.parse_args()
    run(a.source)
