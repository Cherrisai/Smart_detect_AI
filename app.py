"""
app.py  ──  Streamlit CNN Vision Dashboard
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Tabs:
  📸 Image Upload    – single-image inference + detection cards
  🎬 Video Upload    – video analysis with timeline charts
  📷 Live Camera     – real-time webcam inference
  📊 Analytics       – session statistics dashboard

Run:
  streamlit run app.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
from __future__ import annotations

import base64, io, logging, os, tempfile, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image

try:
    from inference_engine import InferenceEngine
    _LOCAL = True
except ImportError:
    _LOCAL = False

log = logging.getLogger("App")

# ── Page setup ────────────────────────────────────────────────
st.set_page_config(
    page_title="CNN Vision Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

/* ── dark canvas ── */
.stApp { background: #07090f; color: #e2e8f0; }
div[data-testid="stSidebar"] { background: #0d1117 !important; border-right: 1px solid #1e2d45; }

/* ── hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d1b2a 0%, #112240 60%, #0a3d62 100%);
    border: 1px solid #1e3a5f; border-radius: 20px;
    padding: 2.4rem 2rem 2rem; margin-bottom: 1.6rem;
    position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; inset: 0;
    background: radial-gradient(ellipse 60% 50% at 80% 50%, rgba(56,189,248,0.07) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 { font-family:'Syne',sans-serif; font-size:2.6rem; font-weight:800;
    background: linear-gradient(90deg,#38bdf8,#818cf8,#fb7185);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    margin:0 0 .4rem; }
.hero p { color:#7d9bb5; font-size:1.05rem; margin:0; font-family:'Space Mono',monospace; }

/* ── stat cards ── */
.card-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:.9rem; margin:1rem 0; }
.card {
    background: linear-gradient(135deg,#0f1b2d,#112240);
    border:1px solid #1e3a5f; border-radius:14px;
    padding:1.3rem 1rem; text-align:center; position:relative; overflow:hidden;
}
.card::after {
    content:''; position:absolute; bottom:0; left:0; right:0; height:3px;
    background: var(--accent, #38bdf8);
    border-radius:0 0 14px 14px;
}
.card .num { font-family:'Space Mono',monospace; font-size:2.8rem; font-weight:700;
    color: var(--accent,#38bdf8); line-height:1; }
.card .lbl { color:#5a7a94; font-size:.78rem; margin-top:.5rem; text-transform:uppercase; letter-spacing:.08em; }
.card .icon { font-size:1.6rem; margin-bottom:.4rem; }

/* accent overrides per card */
.card-face   { --accent:#22d3ee; }
.card-people { --accent:#a78bfa; }
.card-prod   { --accent:#fb923c; }
.card-ms     { --accent:#4ade80; }

/* ── badge tags ── */
.badge {
    display:inline-flex; align-items:center; gap:5px;
    padding:4px 12px; border-radius:999px; font-size:.8rem;
    font-weight:600; margin:3px; border:1px solid;
}
.badge-expr    { background:#0c2d1e; color:#34d399; border-color:#34d399; }
.badge-human   { background:#130d33; color:#a78bfa; border-color:#a78bfa; }
.badge-product { background:#2d1800; color:#fb923c; border-color:#fb923c; }

/* ── section headers ── */
.sec-title { font-size:1.1rem; font-weight:700; color:#38bdf8;
    border-left:3px solid #38bdf8; padding-left:.7rem;
    margin:1.2rem 0 .6rem; }

/* ── tabs ── */
button[data-baseweb="tab"] { font-family:'Syne',sans-serif !important; font-weight:600 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:#38bdf8 !important; border-bottom-color:#38bdf8 !important; }

/* ── progress bars ── */
div[data-testid="stProgress"] > div > div { background:#38bdf8 !important; }

/* ── buttons ── */
.stButton>button {
    background:linear-gradient(135deg,#0ea5e9,#6366f1) !important;
    color:white !important; border:none !important; border-radius:10px !important;
    font-family:'Syne',sans-serif !important; font-weight:700 !important;
    padding:.55rem 1.6rem !important; transition:all .2s !important;
}
.stButton>button:hover { transform:translateY(-2px); box-shadow:0 6px 20px rgba(14,165,233,.35) !important; }

/* ── video frame ── */
.frame-container { border:1px solid #1e3a5f; border-radius:12px; overflow:hidden; }

/* ── sidebar labels ── */
.sidebar-label { color:#7d9bb5; font-size:.8rem; text-transform:uppercase; letter-spacing:.1em; margin:.6rem 0 .2rem; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────
def _init():
    for k, v in {
        "engine": None, "loaded": False,
        "api_url": "http://localhost:8000",
        "use_local": _LOCAL,
        "cam_running": False,
        "history": [],          # list[dict] – last 200 frame results
        "total_frames": 0,
        "session_expr": defaultdict(int),
        "session_prod": defaultdict(int),
        "peak_humans":  0,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v
_init()

# ── Engine helpers ────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CNN models…")
def _load_engine(model_dir, thr):
    if not _LOCAL: return None
    return InferenceEngine(model_dir=model_dir, threshold=thr)

def _api_predict(frame_bgr, annotate=True):
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    try:
        r = requests.post(
            f"{st.session_state.api_url}/api/predict/image",
            files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")},
            params={"annotate": str(annotate).lower()}, timeout=12)
        r.raise_for_status(); return r.json()
    except Exception as e:
        st.error(f"API error: {e}"); return None

def infer(frame_bgr):
    """Route inference to local engine or remote API."""
    if st.session_state.use_local and st.session_state.engine:
        eng = st.session_state.engine
        res = eng.process_frame(frame_bgr)
        ann = eng.annotate(frame_bgr, res)
        _,buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
        d = res.to_dict()
        d["annotated_b64"] = base64.b64encode(buf.tobytes()).decode()
        return d
    return _api_predict(frame_bgr)

def _update_session(d):
    if d is None: return
    st.session_state.total_frames += 1
    for k,v in d.get("expr_counts",{}).items():
        st.session_state.session_expr[k] += v
    for k,v in d.get("product_counts",{}).items():
        st.session_state.session_prod[k] += v
    st.session_state.peak_humans = max(
        st.session_state.peak_humans, d.get("human_count",0))
    hist = st.session_state.history
    hist.append(d)
    if len(hist) > 200:
        st.session_state.history = hist[-200:]

# ── UI Components ─────────────────────────────────────────────

def render_cards(d):
    n_face = len(d.get("faces",[]))
    n_hum  = d.get("human_count", 0)
    n_prod = sum(d.get("product_counts",{}).values())
    ms     = d.get("proc_ms", 0)
    st.markdown(f"""
    <div class="card-grid">
      <div class="card card-face">
        <div class="icon">😊</div>
        <div class="num">{n_face}</div>
        <div class="lbl">Faces Detected</div>
      </div>
      <div class="card card-people">
        <div class="icon">👥</div>
        <div class="num">{n_hum}</div>
        <div class="lbl">People Count</div>
      </div>
      <div class="card card-prod">
        <div class="icon">📦</div>
        <div class="num">{n_prod}</div>
        <div class="lbl">Products Found</div>
      </div>
      <div class="card card-ms">
        <div class="icon">⚡</div>
        <div class="num">{ms:.0f}</div>
        <div class="lbl">Process ms</div>
      </div>
    </div>""", unsafe_allow_html=True)


def render_detections(d):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="sec-title">😊 Face Expressions</div>', unsafe_allow_html=True)
        faces = d.get("faces", [])
        if faces:
            for det in faces:
                emoji = det.get("extra",{}).get("emoji","")
                lbl   = det["label"]
                conf  = det["confidence"]
                st.markdown(f'<span class="badge badge-expr">{emoji} {lbl}</span>', unsafe_allow_html=True)
                st.progress(float(conf), text=f"{conf*100:.1f}%")
                all_p = det.get("extra",{}).get("all_probs",{})
                if all_p:
                    top3 = sorted(all_p.items(), key=lambda x:-x[1])[:3]
                    for l2,p2 in top3:
                        st.progress(float(p2), text=f"  {l2}: {p2*100:.1f}%")
                st.markdown("---")
        else:
            st.info("No faces detected")

    with c2:
        st.markdown('<div class="sec-title">👥 People Detected</div>', unsafe_allow_html=True)
        humans = d.get("humans",[])
        if humans:
            for i,det in enumerate(humans,1):
                st.markdown(
                    f'<span class="badge badge-human">👤 Person {i} — {det["confidence"]*100:.0f}%</span>',
                    unsafe_allow_html=True)
        else:
            st.info("No people detected")

    with c3:
        st.markdown('<div class="sec-title">📦 Products Detected</div>', unsafe_allow_html=True)
        pc = d.get("product_counts",{})
        if pc:
            for lbl, cnt in sorted(pc.items(), key=lambda x:-x[1]):
                st.markdown(
                    f'<span class="badge badge-product">📦 {lbl}</span> '
                    f'<strong style="color:#fb923c">×{cnt}</strong>',
                    unsafe_allow_html=True)
            # Mini bar
            try:
                import plotly.graph_objects as go
                fig = go.Figure(go.Bar(
                    x=list(pc.keys()), y=list(pc.values()),
                    marker=dict(color="#fb923c", opacity=0.85),
                ))
                fig.update_layout(
                    height=180, margin=dict(l=5,r=5,t=5,b=30),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#7d9bb5", size=11),
                    xaxis=dict(gridcolor="#1a2d45"),
                    yaxis=dict(gridcolor="#1a2d45", tickformat="d"),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.bar_chart(pc)
        else:
            st.info("No products detected")


def render_annotated(d, caption="Annotated"):
    b64 = d.get("annotated_b64") or d.get("annotated_b64")
    if b64:
        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        st.image(img, caption=caption, use_container_width=True)


# ── Sidebar ───────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown("## 🔬 CNN Vision")
        st.markdown('<div class="sidebar-label">Backend</div>', unsafe_allow_html=True)

        backend = st.radio("", ["🖥️ Local Engine", "🌐 FastAPI Server"],
                           index=0 if st.session_state.use_local else 1,
                           label_visibility="collapsed")
        st.session_state.use_local = backend.startswith("🖥️")

        if st.session_state.use_local:
            st.markdown('<div class="sidebar-label">Model directory</div>', unsafe_allow_html=True)
            mdir = st.text_input("", "./models", label_visibility="collapsed")
            st.markdown('<div class="sidebar-label">Confidence threshold</div>', unsafe_allow_html=True)
            thr = st.slider("", 0.20, 0.95, 0.50, 0.05, label_visibility="collapsed")
            if st.button("⚙️ Load / Reload Models"):
                with st.spinner("Loading…"):
                    st.session_state.engine = _load_engine(mdir, thr)
                    st.session_state.loaded  = st.session_state.engine is not None
                st.success("✅ Loaded!") if st.session_state.loaded else st.warning("⚠️ Cascade-only mode")
        else:
            st.markdown('<div class="sidebar-label">API URL</div>', unsafe_allow_html=True)
            st.session_state.api_url = st.text_input("", st.session_state.api_url, label_visibility="collapsed")
            if st.button("🔌 Test Connection"):
                try:
                    r = requests.get(f"{st.session_state.api_url}/api/health", timeout=5)
                    st.success(f"✅ {r.json()['status']}") if r.ok else st.error(f"HTTP {r.status_code}")
                except Exception as e:
                    st.error(str(e))

        st.markdown("---")
        st.markdown("### 📊 Session")
        s = st.session_state
        st.metric("Frames processed", s.total_frames)
        st.metric("Peak people count", s.peak_humans)
        dom_e = max(s.session_expr, key=s.session_expr.get) if s.session_expr else "—"
        st.metric("Dominant expression", dom_e)

        if st.button("🗑️ Clear session"):
            for k in ["history","total_frames","peak_humans"]:
                st.session_state[k] = [] if k=="history" else 0
            st.session_state.session_expr = defaultdict(int)
            st.session_state.session_prod = defaultdict(int)
            st.rerun()


# ── Tab: Image ────────────────────────────────────────────────

def tab_image():
    st.markdown('<div class="sec-title">📸 Upload an Image</div>', unsafe_allow_html=True)
    up = st.file_uploader("", type=["jpg","jpeg","png","bmp","webp"], label_visibility="collapsed")
    if not up: return

    raw  = np.frombuffer(up.read(), np.uint8)
    img  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None: st.error("Cannot decode image."); return

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.markdown('<div class="sec-title">Original</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

    with st.spinner("Analysing…"):
        d = infer(img)

    if d is None: return
    _update_session(d)

    with col_ann:
        st.markdown('<div class="sec-title">Annotated</div>', unsafe_allow_html=True)
        render_annotated(d)

    st.markdown("---")
    render_cards(d)
    st.markdown("---")
    render_detections(d)


# ── Tab: Video ────────────────────────────────────────────────

def tab_video():
    st.markdown('<div class="sec-title">🎬 Upload a Video</div>', unsafe_allow_html=True)
    up = st.file_uploader("", type=["mp4","avi","mov","mkv"], label_visibility="collapsed")
    if not up: return

    ca, cb = st.columns(2)
    with ca: every_n   = st.slider("Sample every N frames", 1, 30, 5)
    with cb: max_frames = st.number_input("Max frames", 20, 2000, 200, step=10)

    if not st.button("▶  Analyse Video"): return

    suffix = Path(up.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(up.read()); tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        st.error("Cannot open video."); os.unlink(tmp_path); return

    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 25.0

    prog      = st.progress(0, text="Starting…")
    ann_slot  = st.empty()
    cards_slot= st.empty()

    expr_tl: dict[str,list] = {}
    hum_tl:  list[int]      = []
    prod_tot: dict[str,int] = {}
    fidx = proc = 0

    while proc < max_frames:
        ret, frame = cap.read()
        if not ret: break
        if fidx % every_n == 0:
            d = infer(frame)
            if d:
                _update_session(d)
                proc += 1
                ts = round(fidx / fps_vid, 2)
                for lbl in d.get("expr_counts",{}):
                    expr_tl.setdefault(lbl,[]).append(ts)
                hum_tl.append(d.get("human_count",0))
                for k,v in d.get("product_counts",{}).items():
                    prod_tot[k] = prod_tot.get(k,0)+v
                # live update
                b64 = d.get("annotated_b64")
                if b64:
                    pil = Image.open(io.BytesIO(base64.b64decode(b64)))
                    ann_slot.image(pil, caption=f"Frame {fidx} | {ts:.1f}s", use_container_width=True)
                with cards_slot.container():
                    render_cards(d)
            prog.progress(min(1.0, proc/max_frames), text=f"Frame {fidx} | {proc}/{max_frames} processed")
        fidx += 1

    cap.release(); os.unlink(tmp_path)
    prog.progress(1.0, text="✅ Done!")

    st.markdown("---")
    st.markdown("### 📊 Video Analytics Dashboard")

    m1,m2,m3 = st.columns(3)
    m1.metric("Frames processed", proc)
    m2.metric("Peak people", max(hum_tl) if hum_tl else 0)
    dom = max(expr_tl, key=lambda k:len(expr_tl[k])) if expr_tl else "—"
    m3.metric("Dominant expression", dom)

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Expression Frequency","Product Totals"),
            horizontal_spacing=0.1,
        )
        if expr_tl:
            fig.add_trace(go.Bar(
                x=list(expr_tl.keys()),
                y=[len(v) for v in expr_tl.values()],
                marker_color="#22d3ee", opacity=0.85, name="Expressions",
            ), row=1, col=1)
        if prod_tot:
            fig.add_trace(go.Bar(
                x=list(prod_tot.keys()), y=list(prod_tot.values()),
                marker_color="#fb923c", opacity=0.85, name="Products",
            ), row=1, col=2)
        fig.update_layout(
            height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#7d9bb5",size=12), showlegend=False,
            margin=dict(l=20,r=20,t=40,b=20),
        )
        for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
            fig.update_layout(**{ax: dict(gridcolor="#1a2d45", zerolinecolor="#1a2d45")})
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        pass

    if hum_tl:
        st.markdown('<div class="sec-title">People count over time</div>', unsafe_allow_html=True)
        st.line_chart({"People": hum_tl}, height=160)


# ── Tab: Webcam ───────────────────────────────────────────────

def tab_webcam():
    st.markdown('<div class="sec-title">📷 Live Camera</div>', unsafe_allow_html=True)
    st.info("Click **▶ Start** to begin. Results update in real-time.")

    col_a, col_b, col_c = st.columns([1,1,4])
    with col_a: start = st.button("▶ Start")
    with col_b: stop  = st.button("⏹ Stop")

    if stop:
        st.session_state.cam_running = False
    if start:
        st.session_state.cam_running = True

    if not st.session_state.cam_running: return

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        st.error("❌ Cannot open webcam. Check permissions.")
        st.session_state.cam_running = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    frame_slot = st.empty()
    cards_slot = st.empty()
    fps_slot   = st.empty()

    t0 = time.time(); fc = 0

    while st.session_state.cam_running:
        ret, frame = cap.read()
        if not ret: st.warning("Frame capture failed."); break

        d = infer(frame)
        if d:
            _update_session(d)
            fc += 1
            elapsed = time.time()-t0
            fps_val = fc/elapsed if elapsed > 0 else 0
            fps_slot.markdown(
                f'<span style="font-family:Space Mono,monospace;color:#4ade80;'
                f'font-size:.85rem;">⚡ {fps_val:.1f} FPS | Frame {fc}</span>',
                unsafe_allow_html=True)
            b64 = d.get("annotated_b64")
            if b64:
                pil = Image.open(io.BytesIO(base64.b64decode(b64)))
                frame_slot.image(pil, use_container_width=True)
            with cards_slot.container():
                render_cards(d)

        time.sleep(0.03)
        if not st.session_state.cam_running: break

    cap.release()
    st.info("Camera stopped.")


# ── Tab: Analytics ────────────────────────────────────────────

def tab_analytics():
    st.markdown('<div class="sec-title">📊 Session Analytics</div>', unsafe_allow_html=True)
    s = st.session_state

    if s.total_frames == 0:
        st.info("No frames processed yet. Use Image / Video / Camera tabs first.")
        return

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Total frames", s.total_frames)
    m2.metric("Peak humans",  s.peak_humans)
    dom_e = max(s.session_expr, key=s.session_expr.get) if s.session_expr else "—"
    dom_p = max(s.session_prod, key=s.session_prod.get) if s.session_prod else "—"
    m3.metric("Top expression", dom_e)
    m4.metric("Top product",    dom_p)

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Expression Distribution","Product Counts"),
            specs=[[{"type":"pie"},{"type":"bar"}]],
        )

        if s.session_expr:
            ex = dict(s.session_expr)
            fig.add_trace(go.Pie(
                labels=list(ex.keys()), values=list(ex.values()),
                hole=0.45,
                marker=dict(colors=["#f87171","#fb923c","#facc15","#4ade80",
                                     "#38bdf8","#818cf8","#e879f9"]),
                textfont=dict(size=11),
            ), row=1, col=1)

        if s.session_prod:
            pd_ = dict(s.session_prod)
            fig.add_trace(go.Bar(
                x=list(pd_.keys()), y=list(pd_.values()),
                marker_color="#fb923c", opacity=0.85,
            ), row=1, col=2)

        fig.update_layout(
            height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#7d9bb5",size=12), showlegend=True,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7d9bb5")),
            margin=dict(l=20,r=20,t=50,b=20),
        )
        fig.update_layout(
            xaxis2=dict(gridcolor="#1a2d45"),
            yaxis2=dict(gridcolor="#1a2d45",tickformat="d"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Human count history
        hist = s.history
        if hist:
            hc = [h.get("human_count",0) for h in hist]
            st.markdown('<div class="sec-title">People count – last 200 frames</div>', unsafe_allow_html=True)
            st.line_chart({"People": hc}, height=180)

    except ImportError:
        st.bar_chart(dict(s.session_expr) if s.session_expr else {"no data":0})


# ── Main ──────────────────────────────────────────────────────

def main():
    st.markdown("""
    <div class="hero">
      <h1>🔬 CNN Vision Dashboard</h1>
      <p>Face Expressions · Human Counting · Daily Products Detection — Real-time CNN Inference</p>
    </div>
    """, unsafe_allow_html=True)

    sidebar()

    # Auto-load local engine on first visit
    if (st.session_state.use_local and not st.session_state.loaded and _LOCAL):
        with st.spinner("Auto-loading models…"):
            st.session_state.engine = _load_engine("./models", 0.50)
            st.session_state.loaded = True

    tab1, tab2, tab3, tab4 = st.tabs(["📸 Image", "🎬 Video", "📷 Live Camera", "📊 Analytics"])
    with tab1: tab_image()
    with tab2: tab_video()
    with tab3: tab_webcam()
    with tab4: tab_analytics()


if __name__ == "__main__":
    main()
