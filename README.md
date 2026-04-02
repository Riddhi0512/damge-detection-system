# Industrial Damage Detection System (IDDS)

AI-Powered Product Damage Detection — Full-Stack Application

---

## Project Structure

```
damage-detection/
├── backend/
│   ├── main.py                   # FastAPI app entry point
│   ├── requirements.txt
│   ├── routes/
│   │   └── predict.py            # POST /api/predict endpoint
│   ├── services/
│   │   └── prediction_service.py # Orchestrates inference
│   ├── models/
│   │   └── damage_model.py       # Model placeholder (replace with trained model)
│   └── utils/
│       └── helpers.py
├── frontend/
│   ├── package.json
│   ├── public/index.html
│   └── src/
│       ├── App.js
│       ├── index.js / index.css
│       ├── pages/
│       │   ├── LandingPage.js / .css
│       │   └── Dashboard.js / .css
│       ├── components/
│       │   ├── Sidebar.js / .css
│       │   ├── UploadPanel.js / .css
│       │   ├── ScanOverlay.js / .css
│       │   └── AnalysisResult.js / .css
│       └── services/
│           ├── api.js
│           └── reportGenerator.js
├── start.sh        (Linux/Mac)
├── start.bat       (Windows)
└── README.md
```

---

## Quick Start

### Prerequisites
- Python 3.9+
- Node.js 18+
- npm

### Option A: One-command start (Linux/Mac)
```bash
chmod +x start.sh
./start.sh
```

### Option B: One-command start (Windows)
```bat
start.bat
```

### Option C: Manual start

**Backend**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**Frontend** (new terminal)
```bash
cd frontend
npm install
npm start
```

Open http://localhost:3000 in your browser.

---

## API Reference

### POST /api/predict
Upload an image for damage analysis.

**Request:** `multipart/form-data` with field `file` (JPEG/PNG/WEBP/BMP, max 10MB)

**Response:**
```json
{
  "prediction": "Damaged",
  "confidence": 0.89,
  "severity": "High",
  "bounding_box": [120, 80, 200, 150],
  "defect_type": "Surface Crack",
  "structural_integrity": "CRITICAL",
  "risk_level": "CRITICAL",
  "timestamp": "2024-01-01T12:00:00Z",
  "scan_id": "SCN-A1B2C3D4",
  "image_dimensions": {"width": 640, "height": 480}
}
```

### GET /health
Returns system health status.

---

## Integrating Your Trained Model

Open `backend/models/damage_model.py` and replace:

1. `load_model()` — load your TensorFlow or PyTorch weights
2. `predict_image()` — run real inference on the image bytes

Example (TensorFlow):
```python
import tensorflow as tf
model = tf.saved_model.load("path/to/saved_model")
```

Example (PyTorch):
```python
import torch
model = torch.load("path/to/model.pt")
model.eval()
```

---

## Features

- Industrial dark-theme UI (gunmetal gray, neon blue accents)
- Animated system boot screen (landing page)
- Drag-and-drop image upload
- Real-time scanning animation with beam effect
- Bounding box overlay on detected defects
- Machine-readout style result cards
- System status indicator (READY / SCANNING / COMPLETE)
- Downloadable PDF inspection report
- Sidebar with live system clock and metrics
- Fully connected FastAPI backend
