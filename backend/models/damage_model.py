"""
Plug-and-play model for AI-Based Product Damage Detection System.

Works in 2 modes:
1. Simulation mode (if no model file present)
2. Real model mode (auto-activates when .pth file is added)

Just drop your model at:
    backend/models/damage_model.pth

And restart backend — DONE.
"""

import os
import random
import time
import base64
import io

from PIL import Image, ImageDraw, ImageFilter

# Optional torch imports (only used if model exists)
try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    from torchvision import transforms
except:
    torch = None


# -------------------------
# GLOBALS
# -------------------------
device = None
transform = None


# -------------------------
# LOAD MODEL
# -------------------------
def load_model():
    global device, transform

    model_path = "models/damage_model.pth"

    if torch is not None and os.path.exists(model_path):
        print("✅ Loading REAL model...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.last_channel, 2)

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        model.to(device)

        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

        return model

    else:
        print("⚠️ Model not found. Running in SIMULATION MODE.")
        return None


# -------------------------
# PREDICTION FUNCTION
# -------------------------
def predict_image(image_bytes: bytes, model=None) -> dict:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = img.size
    except Exception:
        width, height = 640, 480
        img = Image.new("RGB", (width, height), color=(30, 30, 30))

    # =========================================
    # 🔥 REAL MODEL MODE
    # =========================================
    if model is not None and torch is not None:
        input_img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_img)
            probs = torch.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

        prediction = pred.item()
        confidence = float(confidence.item())

        if prediction == 0:
            damage_detected = True
            damage_type = "structural_damage"
            severity = "medium"
            bounding_boxes = [[int(width*0.3), int(height*0.3), int(width*0.3), int(height*0.3)]]
        else:
            damage_detected = False
            damage_type = "undamaged"
            severity = "none"
            bounding_boxes = []

    # =========================================
    # 🎭 SIMULATION MODE
    # =========================================
    else:
        time.sleep(0.6)

        rand = random.random()
        damage_detected = rand < 0.55

        if damage_detected:
            confidence = round(random.uniform(0.72, 0.97), 4)
            severity = random.choice(["low", "medium", "high"])
            damage_type = random.choice([
                "scratch",
                "fracture",
                "corrosion",
                "deformation",
                "impact_damage",
                "wear_pattern"
            ])

            bx = random.randint(int(width * 0.1), int(width * 0.35))
            by = random.randint(int(height * 0.1), int(height * 0.35))
            bw = random.randint(int(width * 0.2), int(width * 0.45))
            bh = random.randint(int(height * 0.2), int(height * 0.45))

            bounding_boxes = [[bx, by, bw, bh]]
        else:
            confidence = round(random.uniform(0.80, 0.99), 4)
            severity = "none"
            damage_type = "undamaged"
            bounding_boxes = []

    # -------------------------
    # Heatmap (still simulated)
    # -------------------------
    heatmap_b64 = _generate_heatmap(img, bounding_boxes)

    return {
        "damage_detected": damage_detected,
        "damage_type": damage_type,
        "severity": severity,
        "confidence": confidence,
        "bounding_boxes": bounding_boxes,
        "heatmap_base64": heatmap_b64,
    }


# -------------------------
# HEATMAP GENERATION
# -------------------------
def _generate_heatmap(img: Image.Image, bounding_boxes: list) -> str:
    w, h = img.size
    heatmap = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(heatmap)

    for bb in bounding_boxes:
        bx, by, bw, bh = bb
        cx, cy = bx + bw // 2, by + bh // 2

        for r in range(min(bw, bh) // 2, 0, -4):
            alpha = int(80 * (1 - r / (min(bw, bh) / 2)))
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(255, 40, 40, alpha)
            )

    heatmap = heatmap.filter(ImageFilter.GaussianBlur(radius=6))

    buf = io.BytesIO()
    heatmap.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")