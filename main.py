"""
main.py  ──  FastAPI Deployment Server
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Endpoints
  POST /api/predict/image     →  single image → JSON + annotated b64
  POST /api/predict/video     →  video file   → per-frame JSON + summary
  WS   /ws/live               →  JPEG bytes   → JSON results (real-time)
  GET  /api/health            →  system status
  GET  /api/labels            →  label lists

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
from __future__ import annotations

import base64, logging, os, tempfile, time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference_engine import InferenceEngine, FrameResult

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s – %(message)s", level=logging.INFO)
log = logging.getLogger("FastAPI")

# ── Global engine ─────────────────────────────────────────────
engine: InferenceEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    model_dir = os.getenv("MODEL_DIR", "./models")
    thr       = float(os.getenv("CONF_THRESHOLD", "0.50"))
    gpu       = os.getenv("USE_GPU", "0") == "1"
    log.info("Loading InferenceEngine from %s …", model_dir)
    engine = InferenceEngine(model_dir=model_dir, threshold=thr, use_gpu=gpu)
    log.info("Engine ready.")
    yield
    log.info("Shutdown.")

# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="CNN Vision API",
    description="Face Expressions · Human Counting · Product Detection",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Schemas ───────────────────────────────────────────────────
class DetItem(BaseModel):
    bbox: list[int]; label: str; confidence: float; extra: dict[str,Any] = {}

class PredictResponse(BaseModel):
    success:         bool = True
    faces:           list[DetItem] = []
    humans:          list[DetItem] = []
    products:        list[DetItem] = []
    human_count:     int = 0
    product_counts:  dict[str,int] = {}
    expr_counts:     dict[str,int] = {}
    proc_ms:         float = 0.0
    annotated_b64:   str | None = None

class FrameSummary(BaseModel):
    frame_idx:   int; timestamp_s: float; data: dict[str,Any]

class VideoResponse(BaseModel):
    success:          bool = True
    total_frames:     int = 0
    frames_processed: int = 0
    frames:           list[FrameSummary] = []
    summary:          dict[str,Any] = {}

class HealthResponse(BaseModel):
    status: str; models: dict[str,bool]; ts: float

class LabelsResponse(BaseModel):
    expression_labels: list[str]; product_labels: list[str]

# ── Helpers ───────────────────────────────────────────────────
def _decode(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "Cannot decode image. Send JPEG or PNG.")
    return img

def _to_response(result: FrameResult, frame: np.ndarray | None = None,
                 annotate: bool = True) -> PredictResponse:
    d = result.to_dict()
    resp = PredictResponse(
        faces         = [DetItem(**x) for x in d["faces"]],
        humans        = [DetItem(**x) for x in d["humans"]],
        products      = [DetItem(**x) for x in d["products"]],
        human_count   = d["human_count"],
        product_counts= d["product_counts"],
        expr_counts   = d["expr_counts"],
        proc_ms       = d["proc_ms"],
    )
    if annotate and frame is not None and engine is not None:
        ann = engine.annotate(frame, result)
        _, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
        resp.annotated_b64 = base64.b64encode(buf.tobytes()).decode()
    return resp

# ── Routes ────────────────────────────────────────────────────
@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health():
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    return HealthResponse(
        status="ok",
        models={
            "expression": engine.expr_model is not None,
            "product":    engine.prod_model is not None,
            "face_cascade": engine.face_clf is not None,
            "body_cascade": engine.body_clf is not None,
        },
        ts=time.time(),
    )

@app.get("/api/labels", response_model=LabelsResponse, tags=["System"])
async def labels():
    if engine is None: raise HTTPException(503, "Engine not ready")
    return LabelsResponse(
        expression_labels=engine.expr_labels,
        product_labels=engine.prod_labels,
    )

@app.post("/api/predict/image", response_model=PredictResponse, tags=["Inference"])
async def predict_image(
    file: UploadFile = File(..., description="JPEG or PNG image"),
    annotate: bool = Query(True),
):
    if engine is None: raise HTTPException(503, "Engine not ready")
    data = await file.read()
    if not data: raise HTTPException(400, "Empty file")
    frame  = _decode(data)
    result = engine.process_frame(frame)
    return _to_response(result, frame, annotate)

@app.post("/api/predict/video", response_model=VideoResponse, tags=["Inference"])
async def predict_video(
    file: UploadFile = File(..., description="MP4 / AVI / MOV"),
    every_n: int = Query(5, ge=1, le=60, description="Sample every N frames"),
    max_frames: int = Query(300, ge=1, le=3000),
):
    if engine is None: raise HTTPException(503, "Engine not ready")
    data = await file.read()
    if not data: raise HTTPException(400, "Empty file")

    suffix = Path(file.filename or "v.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data); tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(422, "Cannot open video")

        fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_list: list[FrameSummary] = []
        expr_agg:   dict[str,int] = {}
        prod_agg:   dict[str,int] = {}
        peak_human  = 0
        fidx = proc  = 0

        while proc < max_frames:
            ret, frame = cap.read()
            if not ret: break
            if fidx % every_n == 0:
                r  = engine.process_frame(frame)
                frame_list.append(FrameSummary(
                    frame_idx=fidx, timestamp_s=round(fidx/fps,3), data=r.to_dict()))
                for k,v in r.expr_counts.items():
                    expr_agg[k] = expr_agg.get(k,0)+v
                for k,v in r.product_counts.items():
                    prod_agg[k] = prod_agg.get(k,0)+v
                peak_human = max(peak_human, r.human_count)
                proc += 1
            fidx += 1

        cap.release()
        dom_expr = max(expr_agg, key=expr_agg.get) if expr_agg else None
        return VideoResponse(
            success=True, total_frames=fidx, frames_processed=proc,
            frames=frame_list,
            summary={"dominant_expression": dom_expr,
                     "expression_distribution": expr_agg,
                     "product_totals": prod_agg,
                     "peak_human_count": peak_human},
        )
    finally:
        os.unlink(tmp_path)

@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    """Send raw JPEG bytes → receive JSON detections."""
    await websocket.accept()
    log.info("WS client connected")
    try:
        while True:
            data = await websocket.receive_bytes()
            if not data: continue
            arr   = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "bad frame"}); continue
            if engine is None:
                await websocket.send_json({"error": "engine not ready"}); continue

            result  = engine.process_frame(frame)
            ann     = engine.annotate(frame, result)
            _, buf  = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 72])
            payload = result.to_dict()
            payload["annotated_b64"] = base64.b64encode(buf.tobytes()).decode()
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        log.info("WS client disconnected")
    except Exception as exc:
        log.error("WS error: %s", exc)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app",
                host="0.0.0.0",
                port=int(os.getenv("PORT","8000")),
                reload=bool(int(os.getenv("RELOAD","0"))),
                workers=int(os.getenv("WORKERS","1")))
