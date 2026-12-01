"""Interactive demo: upload a road photo or short video and see the potholes the model finds."""
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from src.config import BEST_MODEL, CONF, IMGSZ, RESULTS
from src.draw import draw
from src.severity import area_fraction, severity

st.set_page_config(page_title="Pothole Vision · Demo", page_icon="🛣️", layout="wide")

# ---- design system: navy brand, teal accent, charcoal text on white / light gray ----
st.markdown("""<style>
:root{--navy:#0B1F3A;--navy-ink:#C9D6EA;--teal:#0D9488;--teal-2:#0F766E;--teal-soft:#E6F6F4;
      --bg-2:#F5F7FA;--line:#E3E8EF;--text:#1F2933;--text-2:#52606D;--text-3:#7B8794;
      --shadow:0 1px 2px rgba(16,24,40,.04),0 1px 3px rgba(16,24,40,.06)}
.block-container{max-width:1160px;padding-top:1.4rem;padding-bottom:3rem}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3{color:var(--navy)!important;letter-spacing:-.02em}
/* brand header */
.pv-hero{background:radial-gradient(700px 300px at 90% -20%,rgba(20,184,166,.22),transparent 60%),linear-gradient(180deg,#0B1F3A,#0E2747);
  border-radius:16px;padding:26px 30px;color:#fff;margin-bottom:22px;display:flex;justify-content:space-between;align-items:center;gap:24px;flex-wrap:wrap}
.pv-hero .brand{display:flex;align-items:center;gap:12px}
.pv-hero .mark{flex:0 0 40px;width:40px;height:40px;border-radius:11px;background:#132B4F;display:grid;place-items:center}
.pv-hero .mark i{width:16px;height:10px;border-radius:50%;background:#14B8A6;box-shadow:0 0 0 4px rgba(20,184,166,.25)}
.pv-hero h1{color:#fff!important;font-size:26px;margin:0;padding:0;line-height:1.2}
.pv-hero p{color:var(--navy-ink);margin:2px 0 0;font-size:14.5px}
.pv-hero .stats{display:flex;gap:10px;flex-wrap:wrap}
.pv-hero .stat{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.14);border-radius:10px;padding:8px 14px;min-width:96px}
.pv-hero .stat b{display:block;font-size:18px;color:#fff}
.pv-hero .stat span{font-size:12px;color:var(--navy-ink)}
/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:42px;padding:0 16px;border-radius:8px 8px 0 0;font-weight:600;color:var(--text-2)}
.stTabs [aria-selected="true"]{color:var(--teal-2)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--teal)!important;height:3px}
/* uploader */
[data-testid="stFileUploaderDropzone"]{background:var(--bg-2);border:1.5px dashed #CFD7E2;border-radius:14px;transition:border-color .2s,background .2s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--teal);background:var(--teal-soft)}
/* buttons */
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;height:44px;padding:0 18px;transition:transform .2s,box-shadow .2s,background .2s}
.stButton>button[kind="primary"],.stDownloadButton>button{background:var(--teal);border-color:var(--teal);color:#fff}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button:hover{background:var(--teal-2);border-color:var(--teal-2);color:#fff;transform:translateY(-1px);box-shadow:0 6px 16px -6px rgba(13,148,136,.55)}
/* metrics as cards */
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 18px;box-shadow:var(--shadow)}
[data-testid="stMetricLabel"] p{color:var(--text-2)!important;font-size:13px!important}
[data-testid="stMetricValue"]{color:var(--navy)!important;font-weight:700}
/* images, tables, alerts */
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line);box-shadow:var(--shadow)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px}
/* sidebar */
section[data-testid="stSidebar"]{background:var(--bg-2);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] h3{font-size:15px;margin-top:6px}
.pv-key{display:grid;gap:8px;margin:6px 0 4px}
.pv-key span{display:flex;align-items:center;gap:8px;background:#fff;border:1px solid var(--line);border-radius:999px;padding:5px 12px;font-size:13px;color:var(--text-2)}
.pv-key i{width:10px;height:10px;border-radius:3px;display:inline-block}
/* empty state */
.pv-empty{border:1px solid var(--line);border-radius:14px;background:#fff;box-shadow:var(--shadow);padding:34px 28px;text-align:center;color:var(--text-2)}
.pv-empty .ico{width:46px;height:46px;border-radius:12px;background:var(--teal-soft);display:grid;place-items:center;margin:0 auto 12px;font-size:22px}
.pv-empty b{display:block;color:var(--navy);font-size:16px;margin-bottom:4px}
.pv-stats{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.pv-stat{flex:1 1 120px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 16px;box-shadow:var(--shadow)}
.pv-stat span{display:block;font-size:13px;color:var(--text-2)}
.pv-stat b{display:block;font-size:26px;color:var(--navy);line-height:1.25}
@media (max-width:640px){.pv-hero{padding:20px;gap:16px}.pv-hero h1{font-size:22px}
  .pv-hero .stats{display:grid;grid-template-columns:repeat(3,1fr);width:100%;gap:8px}
  .pv-hero .stat{min-width:0;padding:8px 10px}.pv-hero .brand{align-items:flex-start}}
.pv-section{font-size:12px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--teal-2);margin:4px 0 8px}
</style>""", unsafe_allow_html=True)

SEV_ORDER = ["minor", "moderate", "severe"]


@st.cache_resource(show_spinner="Loading the pothole model...")
def load_model():
    from ultralytics import YOLO
    return YOLO(str(BEST_MODEL))


def analyze(img, conf):
    r = load_model().predict(img, imgsz=IMGSZ, conf=conf, verbose=False)[0]
    h, w = img.shape[:2]
    polys = [] if r.masks is None else list(r.masks.xy)
    confs = [] if r.boxes is None else r.boxes.conf.tolist()
    fracs = [area_fraction(p, h, w) for p in polys]
    sevs = [severity(f) for f in fracs]
    table = pd.DataFrame({"Pothole": range(1, len(polys) + 1), "Severity": [s.capitalize() for s in sevs],
                          "Share of frame": [f"{f:.2%}" for f in fracs], "Confidence": [f"{c:.0%}" for c in confs]})
    return draw(img, polys, confs, sevs), table


def stat_cards(items):
    cells = "".join(f'<div class="pv-stat"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="pv-stats">{cells}</div>', unsafe_allow_html=True)


def empty_state(icon, title, text):
    st.markdown(f'<div class="pv-empty"><div class="ico">{icon}</div><b>{title}</b>{text}</div>', unsafe_allow_html=True)


def hero():
    stats = ""
    m = RESULTS / "metrics.json"
    if m.exists():
        import json
        d = json.loads(m.read_text())
        stats = (f'<div class="stats"><div class="stat"><b>{d["mask"]["map50"]:.2f}</b><span>mask mAP50</span></div>'
                 f'<div class="stat"><b>{d["box"]["precision"]:.0%}</b><span>precision</span></div>'
                 f'<div class="stat"><b>{d["box"]["recall"]:.0%}</b><span>recall</span></div></div>')
    st.markdown(f'''<div class="pv-hero"><div class="brand"><div class="mark"><i></i></div><div>
      <h1>Pothole Vision</h1><p>Upload a road photo or short video. A YOLO11 model outlines every pothole and rates it by size.</p>
      </div></div>{stats}</div>''', unsafe_allow_html=True)


hero()
if not BEST_MODEL.exists():
    st.error("**No trained model yet.** Run `run_project.bat` first. It trains the model and saves it to "
             "`models/pothole_best.pt`, then this demo will work.")
    st.stop()

with st.sidebar:
    st.markdown("### Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.9, CONF, 0.05,
                     help="Lower finds more potholes but adds false alarms; higher is stricter.")
    st.markdown("### Severity")
    st.markdown('<div class="pv-key">'
                '<span><i style="background:rgb(120,200,250)"></i>Minor: under 0.5% of the frame</span>'
                '<span><i style="background:rgb(255,170,60)"></i>Moderate: 0.5–2%</span>'
                '<span><i style="background:rgb(240,70,70)"></i>Severe: over 2%</span></div>', unsafe_allow_html=True)
    st.caption("Severity is relative size in the frame, not real-world size.")

tab1, tab2 = st.tabs(["Photo", "Video"])

with tab1:
    up = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"], help="JPG or PNG, any size.")
    if not up:
        empty_state("📷", "No photo yet", "Drop a road photo above to see each pothole outlined and rated.")
    else:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("That file couldn't be read as an image. Try a JPG or PNG.")
        else:
            with st.spinner("Finding potholes..."):
                vis, table = analyze(img, conf)
            c1, c2 = st.columns([3, 2], gap="large")
            c1.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)
            ok, png = cv2.imencode(".png", vis)
            c1.download_button("Download marked-up photo", png.tobytes(), file_name=f"{Path(up.name).stem}_potholes.png",
                               mime="image/png")
            with c2:
                st.markdown('<div class="pv-section">Results</div>', unsafe_allow_html=True)
                if len(table):
                    worst = max(table["Severity"].str.lower(), key=SEV_ORDER.index)
                    stat_cards([("Potholes found", len(table)), ("Most severe", worst.capitalize())])
                    st.success(f"Found {len(table)} pothole{'s' if len(table) != 1 else ''}.")
                    st.dataframe(table, hide_index=True, use_container_width=True)
                else:
                    stat_cards([("Potholes found", 0)])
                    st.info("No potholes found at this confidence. Try lowering the threshold in the sidebar.")

with tab2:
    upv = st.file_uploader("Short road video (under a minute works best)", type=["mp4", "mov", "avi"])
    if not upv:
        empty_state("🎬", "No video yet", "Upload a short drive. Each pothole gets a tracking ID, so it's counted once.")
    elif st.button("Find potholes", type="primary"):
        from src.detect_video import process
        from ultralytics import YOLO
        tmp = Path(tempfile.mkdtemp()) / upv.name
        tmp.write_bytes(upv.read())
        try:
            with st.spinner("Processing every frame. This takes about as long as the video on a laptop CPU..."):
                s = process(tmp, YOLO(str(BEST_MODEL)))
        except Exception as e:  # unreadable or unsupported video
            st.error(f"The video couldn't be processed: {e}")
        else:
            n = s["unique_potholes"]
            st.success(f"Done: {n} unique pothole{'s' if n != 1 else ''} in {s['seconds_of_video']} seconds of video.")
            stat_cards([("Unique potholes", s["unique_potholes"]), ("Severe", s["severity"]["severe"]),
                        ("Processing speed", f"{s['processing_fps']} FPS")])
            out = Path("results/video") / f"{tmp.stem}_detected.mp4"
            if out.exists():
                st.video(str(out))
                st.download_button("Download processed video", out.read_bytes(), file_name=out.name, mime="video/mp4")
