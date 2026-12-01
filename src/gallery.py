"""Run the model on every validation image, compare with the hand-drawn labels,
and save the best examples plus honest failure cases for the write-up."""
import json
from pathlib import Path
import cv2
import pandas as pd
from .config import BEST_MODEL, CONF, DATA_YAML, GALLERY, IMGSZ, RESULTS, setup_ultralytics
from .draw import draw
from .severity import area_fraction, severity


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def split_images(split="val"):
    from ultralytics.data.utils import check_det_dataset
    d = check_det_dataset(DATA_YAML)          # downloads the dataset the first time
    return sorted(p for p in Path(d[split]).rglob("*") if p.suffix.lower() in IMG_EXTS)


def val_images():
    return split_images("val")


def gt_count(img_path: Path) -> int:
    """Number of hand-labeled potholes for an image (YOLO label file: one polygon per line)."""
    parts = list(img_path.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    lbl = Path(*parts).with_suffix(".txt")
    return sum(1 for line in lbl.read_text().splitlines() if line.strip()) if lbl.exists() else 0


def run():
    setup_ultralytics()
    from ultralytics import YOLO
    model = YOLO(str(BEST_MODEL))
    rows, cache = [], {}
    for p in val_images():
        r = model.predict(str(p), imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        img = r.orig_img
        h, w = img.shape[:2]
        polys = [] if r.masks is None else list(r.masks.xy)
        confs = [] if r.boxes is None else r.boxes.conf.tolist()
        fracs = [area_fraction(pl, h, w) for pl in polys]
        sevs = [severity(f) for f in fracs]
        cache[p.name] = (img, polys, confs, sevs)
        rows.append({"image": p.name, "gt": gt_count(p), "pred": len(polys),
                     "mean_conf": round(sum(confs) / len(confs), 3) if confs else 0,
                     "max_frac": round(max(fracs), 4) if fracs else 0,
                     **{s: sevs.count(s) for s in ("minor", "moderate", "severe")}})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "val_predictions.csv", index=False)

    df["err"] = (df["pred"] - df["gt"]).abs()
    good = df[(df["err"] == 0) & (df["pred"] > 0)].sort_values(["mean_conf", "pred"], ascending=False).head(6)
    bad = df.sort_values(["err", "gt"], ascending=False).head(3)
    picks = []
    for kind, sub in (("hit", good), ("miss", bad)):
        for _, row in sub.iterrows():
            img, polys, confs, sevs = cache[row["image"]]
            out = draw(img, polys, confs, sevs)
            scale = 720 / max(out.shape[:2])
            out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else out
            name = f"{kind}_{Path(row['image']).stem}.jpg"
            cv2.imwrite(str(GALLERY / name), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
            picks.append({"file": name, "kind": kind, "gt": int(row["gt"]), "pred": int(row["pred"]),
                          "mean_conf": float(row["mean_conf"])})
    summary = {
        "images": int(len(df)),
        "train_images": len(split_images("train")),
        "labeled_potholes": int(df["gt"].sum()),
        "predicted_potholes": int(df["pred"].sum()),
        "exact_count_share": round(float((df["err"] == 0).mean() * 100), 1),
        "severity": {s: int(df[s].sum()) for s in ("minor", "moderate", "severe")},
        "picks": picks,
    }
    (RESULTS / "gallery.json").write_text(json.dumps(summary, indent=2))
    print(f"Gallery: {summary['images']} val images, exact pothole count on {summary['exact_count_share']}%")
    return summary


if __name__ == "__main__":
    run()
