"""
inference_engine.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Shared inference core used by app.py (Streamlit) and main.py (FastAPI).

Detections:
  1. Face expressions  – Haar Cascade + CNN (7 classes)
  2. Human count       – HOG + upper-body cascade fallback
  3. Daily products    – Grid-scan CNN (12 classes)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import logging, os, pickle, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from tensorflow import keras
    _TF = True
except ImportError:
    _TF = False

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s – %(message)s", level=logging.INFO)
log = logging.getLogger("Engine")

_HAAR              = cv2.data.haarcascades
FACE_CASCADE_PATH  = _HAAR + "haarcascade_frontalface_default.xml"
BODY_CASCADE_PATH  = _HAAR + "haarcascade_upperbody.xml"

DEFAULT_IMG_SIZE   = (64, 64)
DEFAULT_EXPR_LABELS = ["angry","disgust","fear","happy","neutral","sad","surprise"]
DEFAULT_PROD_LABELS = [
    "bottle","cup","phone","laptop","book",
    "bag","chair","keyboard","mouse","headphones","pen","glasses",
]

EXPR_EMOJI = {
    "angry":"😠","disgust":"🤢","fear":"😨","happy":"😊",
    "neutral":"😐","sad":"😢","surprise":"😲","unknown":"❓",
}
EXPR_BGR = {
    "angry":(0,0,220),"disgust":(0,140,0),"fear":(130,0,200),
    "happy":(0,210,60),"neutral":(160,160,160),"sad":(210,110,0),
    "surprise":(0,210,210),"unknown":(90,90,90),
}

# ─────────────────────────────────────────────────────────────
@dataclass
class Detection:
    bbox:       tuple
    label:      str
    confidence: float
    extra:      dict = field(default_factory=dict)

    def as_dict(self):
        return {"bbox": list(self.bbox), "label": self.label,
                "confidence": round(self.confidence, 4), "extra": self.extra}

@dataclass
class FrameResult:
    faces:          list = field(default_factory=list)
    humans:         list = field(default_factory=list)
    products:       list = field(default_factory=list)
    human_count:    int  = 0
    product_counts: dict = field(default_factory=dict)
    expr_counts:    dict = field(default_factory=dict)
    proc_ms:        float = 0.0

    def to_dict(self):
        return {
            "faces":          [d.as_dict() for d in self.faces],
            "humans":         [d.as_dict() for d in self.humans],
            "products":       [d.as_dict() for d in self.products],
            "human_count":    self.human_count,
            "product_counts": self.product_counts,
            "expr_counts":    self.expr_counts,
            "proc_ms":        round(self.proc_ms, 2),
        }

# ─────────────────────────────────────────────────────────────
class InferenceEngine:

    def __init__(self, model_dir="./models", threshold=0.50, use_gpu=False):
        self.model_dir   = Path(model_dir)
        self.threshold   = threshold
        self.img_size    = DEFAULT_IMG_SIZE
        self.expr_labels = DEFAULT_EXPR_LABELS[:]
        self.prod_labels = DEFAULT_PROD_LABELS[:]
        self.expr_model  = None
        self.prod_model  = None

        if _TF:
            if not use_gpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            else:
                for g in tf.config.list_physical_devices("GPU"):
                    tf.config.experimental.set_memory_growth(g, True)

        self._load_pickle()
        self._load_models()

        self.face_clf = self._load_cascade(FACE_CASCADE_PATH, "face")
        self.body_clf = self._load_cascade(BODY_CASCADE_PATH, "body")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        log.info("InferenceEngine ready (TF=%s)", _TF)

    # ── loaders ──────────────────────────────────────────────────
    @staticmethod
    def _load_cascade(path, name):
        clf = cv2.CascadeClassifier(path)
        if clf.empty(): log.warning("Cascade missing: %s", name); return None
        log.info("Cascade OK: %s", name); return clf

    def _load_pickle(self):
        pkl = self.model_dir / "metadata.pkl"
        if not pkl.exists(): return
        try:
            with open(pkl, "rb") as f: meta = pickle.load(f)
            self.img_size = tuple(meta.get("img_size", self.img_size))
            e = meta.get("expression", {}); p = meta.get("product", {})
            if e.get("labels"): self.expr_labels = e["labels"]
            if p.get("labels"): self.prod_labels = p["labels"]
            log.info("Pickle loaded. Expr=%d  Prod=%d", len(self.expr_labels), len(self.prod_labels))
        except Exception as exc:
            log.error("Pickle error: %s", exc)

    def _load_models(self):
        if not _TF: return
        for attr, fname, tag in [
            ("expr_model","expression_model.keras","Expr"),
            ("prod_model","product_model.keras","Prod"),
        ]:
            p = self.model_dir / fname
            if p.exists():
                try:
                    setattr(self, attr, keras.models.load_model(str(p)))
                    log.info("%s model loaded", tag)
                except Exception as exc:
                    log.error("%s load error: %s", tag, exc)
            else:
                log.warning("%s model not found: %s", tag, p)

    # ── helpers ───────────────────────────────────────────────────
    def _preprocess(self, roi_bgr):
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        rsz = cv2.resize(rgb, self.img_size)
        return np.expand_dims(rsz.astype(np.float32) / 255.0, 0)

    def _classify(self, model, roi_bgr, labels):
        if model is None or roi_bgr is None or roi_bgr.size == 0:
            return "unknown", 0.0, {}
        try:
            probs = model.predict(self._preprocess(roi_bgr), verbose=0)[0]
            idx   = int(np.argmax(probs))
            return labels[idx], float(probs[idx]), {l: round(float(v),4) for l,v in zip(labels,probs)}
        except Exception as exc:
            log.debug("Classify err: %s", exc); return "unknown", 0.0, {}

    @staticmethod
    def _nms(boxes, scores, thr=0.45):
        if not boxes: return []
        b = np.array(boxes, float)
        x1,y1,x2,y2 = b[:,0],b[:,1],b[:,2],b[:,3]
        areas = (x2-x1+1)*(y2-y1+1)
        order = np.array(scores).argsort()[::-1]
        keep  = []
        while order.size:
            i = order[0]; keep.append(i)
            xx1 = np.maximum(x1[i],x1[order[1:]]); yy1 = np.maximum(y1[i],y1[order[1:]])
            xx2 = np.minimum(x2[i],x2[order[1:]]); yy2 = np.minimum(y2[i],y2[order[1:]])
            iou = (np.maximum(0,xx2-xx1+1)*np.maximum(0,yy2-yy1+1)) / \
                  (areas[i]+areas[order[1:]]-(np.maximum(0,xx2-xx1+1)*np.maximum(0,yy2-yy1+1)))
            order = order[np.where(iou<=thr)[0]+1]
        return [boxes[i] for i in keep]

    # ── public ────────────────────────────────────────────────────
    def process_frame(self, frame_bgr):
        t0  = time.perf_counter()
        res = FrameResult()
        if frame_bgr is None or frame_bgr.size == 0: return res

        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        res.faces    = self._detect_faces(frame_bgr, gray)
        res.humans   = self._detect_humans(frame_bgr)
        res.products = self._detect_products(frame_bgr)

        res.human_count = len(res.humans)
        for d in res.products:
            res.product_counts[d.label] = res.product_counts.get(d.label,0)+1
        for d in res.faces:
            res.expr_counts[d.label] = res.expr_counts.get(d.label,0)+1

        res.proc_ms = (time.perf_counter()-t0)*1000
        return res

    def _detect_faces(self, frame, gray):
        dets = []
        if self.face_clf is None: return dets
        faces = self.face_clf.detectMultiScale(
           gray,
           scaleFactor=1.08,
           minNeighbors=6,
           minSize=(28, 28)
        )
        if not isinstance(faces,np.ndarray) or len(faces)==0: return dets
        for x,y,w,h in faces:
            pad = int(min(w,h)*0.12)
            x1,y1 = max(0,x-pad),max(0,y-pad)
            x2,y2 = min(frame.shape[1],x+w+pad),min(frame.shape[0],y+h+pad)
            roi   = frame[y1:y2,x1:x2]
            if roi.size==0: continue
            label,conf,all_p = self._classify(self.expr_model,roi,self.expr_labels)
            if self.expr_model is not None and conf<self.threshold: label="unknown"
            dets.append(Detection((x,y,w,h),label,conf,
                {"emoji":EXPR_EMOJI.get(label,""),"all_probs":all_p}))
        return dets

    def _detect_humans(self, frame):
        dets = []
        try:
            rects,weights = self.hog.detectMultiScale(frame,winStride=(8,8),padding=(4,4),scale=1.05)
        except cv2.error: rects,weights = [],np.array([])
        if len(rects):
            boxes  = [(x,y,x+w,y+h) for x,y,w,h in rects]
            scores = weights.flatten().tolist() if len(weights) else [0.9]*len(rects)
            for i,(x1,y1,x2,y2) in enumerate(self._nms(boxes,scores)):
                sc = scores[i] if i<len(scores) else 0.9
                dets.append(Detection((x1,y1,x2-x1,y2-y1),"person",min(float(sc),1.0)))
            return dets
        if self.body_clf is not None:
            gray2 = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            bodies = self.body_clf.detectMultiScale(
               gray2,
               scaleFactor=1.1,
               minNeighbors=4,
               minSize=(50, 50)
            )
            if isinstance(bodies,np.ndarray) and len(bodies):
                for x,y,w,h in bodies:
                    dets.append(Detection((x,y,w,h),"person",0.72))
        return dets

    def _detect_products(self, frame):
        dets = []
        if self.prod_model is None: return dets
        H,W = frame.shape[:2]
        seen = set()
        for rows,cols in [(3,3),(2,2)]:
            for r in range(rows):
                for c in range(cols):
                    y1,y2 = r*H//rows,(r+1)*H//rows
                    x1,x2 = c*W//cols,(c+1)*W//cols
                    roi   = frame[y1:y2,x1:x2]
                    if roi.size==0: continue
                    label,conf,all_p = self._classify(self.prod_model,roi,self.prod_labels)
                    if conf<self.threshold: continue
                    key = f"{label}_{r}_{c}"
                    if key in seen: continue
                    seen.add(key)
                    dets.append(Detection((x1,y1,x2-x1,y2-y1),label,conf,{"all_probs":all_p}))
        return dets

    def annotate(self, frame_bgr, result):
        vis  = frame_bgr.copy()
        font = cv2.FONT_HERSHEY_DUPLEX
        fs   = 0.48
        for d in result.faces:
            x,y,w,h = d.bbox
            col = EXPR_BGR.get(d.label,(180,180,180))
            cv2.rectangle(vis,(x,y),(x+w,y+h),col,2)
            tag = f"{EXPR_EMOJI.get(d.label,'')} {d.label} {d.confidence*100:.0f}%"
            (tw,th),_ = cv2.getTextSize(tag,font,fs,1)
            cv2.rectangle(vis,(x,y-th-8),(x+tw+6,y),col,-1)
            cv2.putText(vis,tag,(x+3,y-4),font,fs,(255,255,255),1,cv2.LINE_AA)
        for d in result.humans:
            x,y,w,h = d.bbox
            cv2.rectangle(vis,(x,y),(x+w,y+h),(200,130,40),2)
            tag = f"Person {d.confidence*100:.0f}%"
            (tw,th),_ = cv2.getTextSize(tag,font,fs,1)
            cv2.rectangle(vis,(x,y-th-8),(x+tw+6,y),(200,130,40),-1)
            cv2.putText(vis,tag,(x+3,y-4),font,fs,(255,255,255),1,cv2.LINE_AA)
        for d in result.products:
            x,y,w,h = d.bbox
            cv2.rectangle(vis,(x,y),(x+w,y+h),(0,165,255),1)
            cv2.putText(vis,f"{d.label} {d.confidence*100:.0f}%",
                        (x+4,y+18),font,0.42,(0,165,255),1,cv2.LINE_AA)
        # HUD
        lines = [f"Faces:  {len(result.faces)}",f"People: {result.human_count}"]
        lines += [f"{k}: {v}" for k,v in sorted(result.product_counts.items())]
        lines += [f"  {result.proc_ms:.0f} ms"]
        lh=22; bh=lh*len(lines)+14
        ov = vis.copy()
        cv2.rectangle(ov,(4,4),(204,4+bh),(10,12,20),-1)
        cv2.addWeighted(ov,0.65,vis,0.35,0,vis)
        for i,line in enumerate(lines):
            cv2.putText(vis,line,(9,20+lh*i),font,0.50,(0,230,150),1,cv2.LINE_AA)
        return vis
