"""
Flask web service for plant disease classification using the
EfficientNet-B0 ONNX model.

Endpoints:
- GET  /health   : health check
- POST /predict  : upload an image and get top-K predictions

The service:
- Loads models/efficientnet_b0.onnx with onnxruntime.
- Loads class_to_idx from efficientnet_b0_complete.pth.
- Applies the same preprocessing as in test_onnx_inference.py.
"""

from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image
from flask import Flask, jsonify, request
import onnxruntime as ort
import torch  # 用于读取 checkpoint，推理仍由 onnxruntime 完成


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

ONNX_MODEL_PATH = MODEL_DIR / "efficientnet_b0.onnx"
CHECKPOINT_PATH = MODEL_DIR / "efficientnet_b0_complete.pth"

# Input size and normalization must match training-time preprocessing
INPUT_SIZE = (224, 224)  # (H, W)
MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")


# -----------------------------------------------------------------------------
# Utilities: class mapping and preprocessing
# -----------------------------------------------------------------------------

def load_class_names(checkpoint_path: Path):
    """
    Load class_to_idx from the training checkpoint and build an ordered
    list of class names, where index i corresponds to class i.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "class_to_idx" not in ckpt:
        raise ValueError("Checkpoint does not contain 'class_to_idx' mapping.")

    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}

    num_classes = ckpt.get("num_classes", len(idx_to_class))
    class_names = [idx_to_class[i] for i in range(num_classes)]

    return class_names


def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    """
    Convert a PIL image into a normalized (1, 3, H, W) float32 numpy array.

    Steps:
    - Convert to RGB
    - Resize to INPUT_SIZE
    - Scale to [0, 1]
    - Normalize with ImageNet mean / std
    - Reorder to (1, C, H, W)
    """
    img = img.convert("RGB")
    img = img.resize(INPUT_SIZE)

    img_np = np.array(img).astype("float32") / 255.0  # H, W, C in [0, 1]
    img_np = (img_np - MEAN) / STD                    # normalize
    img_np = np.transpose(img_np, (2, 0, 1))          # to (C, H, W)
    img_np = img_np[np.newaxis, ...]                  # to (1, C, H, W)

    return img_np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


# -----------------------------------------------------------------------------
# Model loading (ONNX Runtime)
# -----------------------------------------------------------------------------

# Load class names once at startup
CLASS_NAMES = load_class_names(CHECKPOINT_PATH)
NUM_CLASSES = len(CLASS_NAMES)

# Create a shared ONNX Runtime session
if not ONNX_MODEL_PATH.exists():
    raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL_PATH}")

ORT_SESSION = ort.InferenceSession(
    ONNX_MODEL_PATH.as_posix(),
    providers=["CPUExecutionProvider"],
)
INPUT_NAME = ORT_SESSION.get_inputs()[0].name


# -----------------------------------------------------------------------------
# Flask application
# -----------------------------------------------------------------------------

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint. Returns a simple JSON payload to indicate
    that the service is up.
    """
    return jsonify({"status": "ok", "num_classes": NUM_CLASSES})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Image classification endpoint.

    Request:
        Content-Type: multipart/form-data
        Field name: "file" (single image)

    Response (JSON):
        {
            "top_k": [
                {"rank": 1, "index": 0, "class": "...", "prob": 0.97},
                ...
            ],
            "best": {
                "index": 0,
                "class": "...",
                "prob": 0.97
            }
        }
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part. Use form field name 'file'."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        # Read uploaded image into PIL
        image_bytes = file.read()
        img = Image.open(BytesIO(image_bytes))
    except Exception as e:
        return jsonify({"error": f"Failed to read image: {e}"}), 400

    # Preprocess and run ONNX inference
    x = preprocess_pil_image(img)
    outputs = ORT_SESSION.run(None, {INPUT_NAME: x})
    logits = outputs[0][0]  # shape: (num_classes,)

    probs = softmax(logits)
    top_k = min(5, NUM_CLASSES)
    top_indices = np.argsort(probs)[::-1][:top_k]

    top_k_results = []
    for rank, idx in enumerate(top_indices, start=1):
        top_k_results.append(
            {
                "rank": rank,
                "index": int(idx),
                "class": CLASS_NAMES[idx],
                "prob": float(probs[idx]),
            }
        )

    best_idx = int(top_indices[0])
    best = {
        "index": best_idx,
        "class": CLASS_NAMES[best_idx],
        "prob": float(probs[best_idx]),
    }

    return jsonify({"top_k": top_k_results, "best": best})


# -----------------------------------------------------------------------------
# Entry point for local development
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # For local testing only. In production (Docker / cloud),
    # use a WSGI server such as gunicorn or uvicorn.
    app.run(host="0.0.0.0", port=5000, debug=True)
