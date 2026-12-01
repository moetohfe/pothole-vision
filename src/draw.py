"""Clean, consistent overlays for detections (one blue accent, severity shown by label)."""
import cv2
import numpy as np

SEV_BGR = {"minor": (250, 200, 120), "moderate": (60, 170, 255), "severe": (70, 70, 240)}


def draw(img, polys, confs, sevs, alpha=0.35, hud=None):
    out = img.copy()
    overlay = img.copy()
    h, w = img.shape[:2]
    t = max(1, round(min(h, w) / 360))
    for poly, sev in zip(polys, sevs):
        if len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], SEV_BGR[sev])
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    for poly, conf, sev in zip(polys, confs, sevs):
        if len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, SEV_BGR[sev], t + 1, cv2.LINE_AA)
        x, y = pts[:, 0, 0].min(), pts[:, 0, 1].min()
        label = f"{sev} {conf:.0%}"
        fs = 0.45 * t
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        y0 = max(th + 8, y - 4)
        cv2.rectangle(out, (x, y0 - th - 8), (x + tw + 10, y0), (24, 18, 12), -1)
        cv2.putText(out, label, (x + 5, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    if hud:
        fs = 0.55 * t
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        cv2.rectangle(out, (10, 10), (30 + tw, 30 + th), (24, 18, 12), -1)
        cv2.putText(out, hud, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out
