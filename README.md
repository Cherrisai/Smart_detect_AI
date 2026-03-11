# CNN Vision Dashboard — End-to-End Guide

> **Face Expressions · Human Counting · Daily Products Detection**  
> Jupyter training → FastAPI deployment → Streamlit dashboard

---

## 📁 File Structure

```
project/
├── CNN_MultiTask_Training.ipynb   ← Train & export models (start here)
├── inference_engine.py            ← Shared detection core
├── main.py                        ← FastAPI REST + WebSocket API
├── app.py                         ← Streamlit UI dashboard
├── requirements.txt
└── models/                        ← Created by the notebook
    ├── expression_model.keras
    ├── product_model.keras
    ├── metadata.pkl
    └── labels.json
```

---

## ⚡ Quick Start

### 1 — Install
```bash
pip install -r requirements.txt
```

### 2 — Train (Jupyter)
```bash
jupyter notebook CNN_MultiTask_Training.ipynb
```
Run all cells top-to-bottom.  
Models are saved to `./models/`.

> **Use real data for better accuracy:**
> - Expressions → [FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
> - Products → COCO subset or your own photos
> 
> Place images in `data/expressions/<label>/` and `data/products/<label>/`

### 3a — Streamlit only (local engine)
```bash
streamlit run app.py
```
Open http://localhost:8501

### 3b — FastAPI + Streamlit (production mode)
```bash
# Terminal 1
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2
streamlit run app.py
# Sidebar → switch to "FastAPI Server" → URL: http://localhost:8000
```

---

## 🖥️ Dashboard Tabs

| Tab | What it does |
|-----|-------------|
| 📸 Image | Upload a photo → instant detection with annotation |
| 🎬 Video | Upload MP4/AVI → frame-by-frame analysis + timeline charts |
| 📷 Live Camera | Webcam feed → real-time FPS inference + live cards |
| 📊 Analytics | Session-wide charts: expression pie, product bar, human timeline |

---

## 🔌 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | System + model status |
| GET | `/api/labels` | Expression & product labels |
| POST | `/api/predict/image` | Single image → JSON + annotated b64 |
| POST | `/api/predict/video` | Video file → per-frame JSON + summary |
| WS | `/ws/live` | JPEG bytes in → JSON + annotated b64 out |

Swagger docs: http://localhost:8000/docs

---

## 🔬 Detection Pipeline

```
Frame (BGR)
  │
  ├─► Haar Cascade face detection
  │     └─► [faces] → CNN ExpressionCNN → label + confidence
  │
  ├─► HOG people detector + upper-body cascade fallback
  │     └─► [persons] → count
  │
  └─► 3×3 + 2×2 grid scan
        └─► [ROIs] → CNN ProductCNN → label + confidence → per-class count
```

---

## 🌱 Extend the System

### Add more expression classes
Edit `cfg.EXPR_LABELS` in the notebook, add data folders, retrain.

### Add more product classes  
Edit `cfg.PROD_LABELS` in the notebook, add data folders, retrain.

### Swap to YOLO for better object detection
Replace `_detect_products()` in `inference_engine.py` with:
```python
net = cv2.dnn.readNet("yolov8n.onnx")
# ... ONNX inference on frame
```

---

## 🐳 Docker

```dockerfile
FROM python:3.10-slim
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t cnn-vision .
docker run -p 8000:8000 -v $(pwd)/models:/app/models cnn-vision
```

---

## ⚙️ Environment Variables (FastAPI)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIR` | `./models` | Path to trained model files |
| `CONF_THRESHOLD` | `0.50` | Minimum detection confidence |
| `USE_GPU` | `0` | Set `1` to enable GPU inference |
| `PORT` | `8000` | API server port |
| `WORKERS` | `1` | Uvicorn worker count |
