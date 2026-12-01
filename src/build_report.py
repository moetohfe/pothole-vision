"""Build the self-contained case-study page (reports/pothole_story.html) from the results folder.
Every number on the page comes from these files; nothing is typed in by hand."""
import base64
import json
from datetime import date
import pandas as pd
from .config import ROOT, GALLERY, REPORTS, RESULTS, TEMPLATES, VIDEO_OUT

GITHUB_URL = ""
# dataset photos that carry a TV-station graphic or stock-photo watermark: fine for training,
# but not shown on the page
HIDE_FROM_PAGE = {"youtube-100_jpg", "images274_jpg"}   # paste your repo link here to show a "View the code" button


def b64(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def pretty_cpu(cpu: str) -> str:
    c = (cpu or "").lower()
    if "qualcomm" in c:
        return "Qualcomm Snapdragon"
    if "intel" in c:
        return "Intel"
    if "amd" in c:
        return "AMD"
    return cpu or "laptop"


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def curve():
    p = RESULTS / "training_curve.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    c.columns = [x.strip() for x in c.columns]
    return {"epoch": c["epoch"].astype(int).tolist(),
            "box": c["metrics/mAP50(B)"].round(4).tolist(),
            "mask": c["metrics/mAP50(M)"].round(4).tolist()}


def build():
    metrics, gallery = load("metrics.json"), load("gallery.json")
    if not metrics or not gallery:
        raise SystemExit("Run training, evaluate and gallery first.")
    from .data import source_of
    shown = [p for p in gallery["picks"] if source_of(p["file"].split("_", 1)[1]) not in HIDE_FROM_PAGE]
    gallery["picks"] = [p for p in shown if p["kind"] == "hit"][:3] + [p for p in shown if p["kind"] == "miss"][:3]
    for pk in gallery["picks"]:
        pk["src"] = b64(GALLERY / pk["file"])
    hits = [p for p in gallery["picks"] if p["kind"] == "hit"]
    hero = max(hits, key=lambda p: (p["pred"], p["mean_conf"])) if hits else None
    bench = load("benchmark.json")
    if bench:
        bench["cpu"] = pretty_cpu(bench.get("cpu"))
    c = curve()
    raw = pd.read_csv(RESULTS / "training_curve.csv")
    raw.columns = [x.strip() for x in raw.columns]
    if "time" in raw:
        from .train import total_minutes
        metrics["train_minutes"] = round(total_minutes(raw["time"]), 1)
    metrics["epochs"] = len(c["epoch"]) if c else None
    videos = load("videos.json") or []
    for v in videos:
        f = VIDEO_OUT / (v["video"].rsplit(".", 1)[0] + "_frame.jpg")
        v["frame"] = b64(f) if f.exists() else ""
    data = {
        "metrics": metrics, "gallery": gallery, "curve": c,
        "potholes": load("detroit_potholes.json"), "benchmark": bench, "videos": videos,
        "dataset": {"train": gallery.get("train_images", 0), "val": gallery["images"],
                    "source": (ROOT / "datasets" / "source.txt").read_text().strip()
                    if (ROOT / "datasets" / "source.txt").exists() else "public pothole dataset"},
        "hero": hero["src"] if hero else None,
        "heroCaption": f"{hero['pred']} found, {round(hero['mean_conf'] * 100)}% avg confidence" if hero else "",
        "split": json.loads((ROOT / "datasets" / "split.json").read_text())
                 if (ROOT / "datasets" / "split.json").exists() else None,
        "leaky": load("metrics_publisher_split.json"),
        "github": GITHUB_URL, "generated": date.today().strftime("%B %d, %Y"),
    }
    html = (TEMPLATES / "report.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = REPORTS / "pothole_story.html"
    out.write_text(html, encoding="utf-8")
    print(f"Project page: {out} ({out.stat().st_size // 1024} KB)")
    return out


if __name__ == "__main__":
    build()
