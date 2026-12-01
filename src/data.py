"""Download the pothole segmentation dataset and write a YOLO data file pointing at it.

Source 1: Ultralytics pothole-seg (YOLO polygon labels).
Source 2 (backup): a Roboflow pothole set on Hugging Face (COCO polygons, converted here to YOLO)."""
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from .config import ROOT

DATA_DIR = ROOT / "datasets"
DATA_FILE = DATA_DIR / "pothole.yaml"
CLEAN = DATA_DIR / "pothole-clean"
DATA_VERSION = "grouped-split-v1"     # bump to force a retrain when the split changes
VAL_SHARE = 0.2
ULTRA = "https://github.com/ultralytics/assets/releases/download/v0.0.0/pothole-seg.zip"
HF = "https://huggingface.co/datasets/manot/pothole-segmentation/resolve/main/data/{}.zip"
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def fetch(url, dest: Path):
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "pothole-vision"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()


def unzip(z: Path, dest: Path):
    with zipfile.ZipFile(z) as f:
        f.extractall(dest)
    z.unlink()


def image_dirs(root: Path):
    """Find the train and val image folders whatever the zip layout is."""
    dirs = {p.parent for p in root.rglob("*") if p.suffix.lower() in IMG}
    def pick(*keys):
        for d in sorted(dirs, key=lambda d: len(d.parts)):
            s = str(d.relative_to(root)).lower().replace("\\", "/")
            if any(k in s.split("/") for k in keys):
                return d
    return pick("train"), pick("val", "valid", "validation")


def coco_to_yolo(split_dir: Path):
    """Convert a Roboflow COCO export (_annotations.coco.json) to YOLO segmentation labels."""
    ann = next(split_dir.glob("*.json"))
    coco = json.loads(ann.read_text())
    imgs = {i["id"]: i for i in coco["images"]}
    out_img, out_lbl = split_dir / "images", split_dir / "labels"
    out_img.mkdir(exist_ok=True); out_lbl.mkdir(exist_ok=True)
    lines = {i: [] for i in imgs}
    for a in coco["annotations"]:
        im = imgs[a["image_id"]]
        for seg in a.get("segmentation") or []:
            if isinstance(seg, list) and len(seg) >= 6:
                pts = [f"{v / (im['width'] if k % 2 == 0 else im['height']):.6f}" for k, v in enumerate(seg)]
                lines[a["image_id"]].append("0 " + " ".join(pts))
    for i, im in imgs.items():
        src = split_dir / im["file_name"]
        if src.exists():
            shutil.move(str(src), out_img / src.name)
            (out_lbl / Path(src.name).with_suffix(".txt")).write_text("\n".join(lines[i]))


def source_of(name: str) -> str:
    """Roboflow names copies of one photo 'images95_jpg.rf.<hash>.jpg': everything before '.rf.' is the source."""
    return name.split(".rf.")[0].lower()


def label_for(img: Path) -> Path:
    """YOLO convention: same path with the last 'images' folder swapped for 'labels'."""
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def grouped_split(raw_root: Path, seed: int = 0) -> dict:
    """Pool every image, group copies by source photo, and split by group so no photo
    (or a copy of it) is in both train and val. Val keeps one copy per source."""
    import random
    images = sorted(p for p in raw_root.rglob("*") if p.suffix.lower() in IMG and "images" in p.parts)
    groups = {}
    for p in images:
        groups.setdefault(source_of(p.name), []).append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = round(len(keys) * VAL_SHARE)
    val_keys, train_keys = set(keys[:n_val]), set(keys[n_val:])
    shutil.rmtree(CLEAN, ignore_errors=True)
    for split in ("train", "val"):
        (CLEAN / split / "images").mkdir(parents=True)
        (CLEAN / split / "labels").mkdir(parents=True)
    counts = {"train": 0, "val": 0}
    for k in keys:
        split = "val" if k in val_keys else "train"
        members = groups[k][:1] if split == "val" else groups[k]
        for img in members:
            shutil.copy2(img, CLEAN / split / "images" / img.name)
            lbl = label_for(img)
            (CLEAN / split / "labels" / (img.stem + ".txt")).write_text(lbl.read_text() if lbl.exists() else "")
            counts[split] += 1
    assert not (val_keys & train_keys)
    stats = {"sources": len(keys), "train_sources": len(train_keys), "val_sources": len(val_keys),
             "train_images": counts["train"], "val_images": counts["val"],
             "raw_images": len(images)}
    (DATA_DIR / "split.json").write_text(json.dumps(stats, indent=2))
    return stats


def leakage(raw_root: Path) -> dict:
    """How many original val images had a copy of the same photo in train (the publisher's split)."""
    tr = {source_of(p.name) for p in (raw_root / "train" / "images").iterdir()}
    va = [source_of(p.name) for p in (raw_root / "valid" / "images").iterdir()]
    return {"val_images": len(va), "val_with_copy_in_train": sum(v in tr for v in va)}


def prepare() -> str:
    if DATA_FILE.exists() and DATA_VERSION in DATA_FILE.read_text():
        return str(DATA_FILE)
    raw = DATA_DIR / "pothole-seg"
    if not raw.exists():
        download()
    leak = leakage(raw) if (raw / "valid").exists() else {}
    stats = grouped_split(raw)
    stats["original_split"] = leak
    (DATA_DIR / "split.json").write_text(json.dumps(stats, indent=2))
    DATA_FILE.write_text(
        f"# written by src/data.py ({DATA_VERSION}) - source: {(DATA_DIR / 'source.txt').read_text().strip()}\n"
        f"path: {CLEAN.as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: pothole\n")
    print(f"  grouped split: {stats['train_images']} train images ({stats['train_sources']} source photos) / "
          f"{stats['val_images']} val images ({stats['val_sources']} source photos), no photo in both")
    if leak:
        print(f"  (the publisher's split had {leak['val_with_copy_in_train']} of {leak['val_images']} "
              f"val images with a copy in train)")
    return str(DATA_FILE)


def download():
    DATA_DIR.mkdir(exist_ok=True)
    root = DATA_DIR / "pothole-seg"
    try:
        fetch(ULTRA, DATA_DIR / "pothole-seg.zip")
        unzip(DATA_DIR / "pothole-seg.zip", DATA_DIR)
        source = "Ultralytics pothole-seg"
    except Exception as e:
        print(f"  Ultralytics download failed ({e}); using the Hugging Face backup")
        shutil.rmtree(root, ignore_errors=True)
        for split in ("train", "valid"):
            fetch(HF.format(split), DATA_DIR / f"{split}.zip")
            unzip(DATA_DIR / f"{split}.zip", root / split)
            coco_to_yolo(root / split)
        source = "Roboflow pothole-segmentation (Hugging Face)"
    (DATA_DIR / "source.txt").write_text(source)
    print(f"  downloaded: {source}")


if __name__ == "__main__":
    print(prepare())
