"""
Test ONNX inference for the EfficientNet-B0 plant disease classifier.

This script:
- Loads models/efficientnet_b0.onnx with onnxruntime.
- Reuses the class_to_idx mapping from efficientnet_b0_complete.pth.
- Runs a forward pass on a single image and prints top-K predictions.
"""

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import onnxruntime as ort
import torch  # 用于读取 .pth checkpoint（不是跑推理）


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

ONNX_MODEL_PATH = MODEL_DIR / "efficientnet_b0.onnx"
CHECKPOINT_PATH = MODEL_DIR / "efficientnet_b0_complete.pth"

# 测试图片路径：可以在命令行传入，也可以修改默认值
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "demo" / "sample_leaf.jpg"

INPUT_SIZE = (224, 224)  # (H, W)
MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def load_class_names(checkpoint_path: Path):
    """
    Load class_to_idx from the training checkpoint and build idx_to_class list.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "class_to_idx" not in ckpt:
        raise ValueError("Checkpoint does not contain 'class_to_idx' mapping.")

    class_to_idx = ckpt["class_to_idx"]
    # Invert mapping: idx -> class_name
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}

    # Build ordered list where index i corresponds to class i
    num_classes = ckpt.get("num_classes", len(idx_to_class))
    class_names = [idx_to_class[i] for i in range(num_classes)]

    return class_names


def preprocess_image(image_path: Path) -> np.ndarray:
    """
    Load an RGB image, resize to INPUT_SIZE, normalize, and return
    a (1, 3, H, W) float32 numpy array.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img = img.resize(INPUT_SIZE)

    img_np = np.array(img).astype("float32") / 255.0  # H, W, C in [0, 1]
    img_np = (img_np - MEAN) / STD                     # normalize with ImageNet stats
    img_np = np.transpose(img_np, (2, 0, 1))           # to (C, H, W)
    img_np = img_np[np.newaxis, ...]                   # to (1, C, H, W)

    return img_np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


# -----------------------------------------------------------------------------
# Main testing logic
# -----------------------------------------------------------------------------

def run_onnx_inference(image_path: Path, top_k: int = 5):
    """
    Run ONNX inference on a single image and print top-K predictions.
    """
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL_PATH}")

    # Load class names from checkpoint
    class_names = load_class_names(CHECKPOINT_PATH)
    num_classes = len(class_names)
    print(f"[INFO] Loaded {num_classes} classes from checkpoint.")

    # Preprocess input image
    x = preprocess_image(image_path)
    print(f"[INFO] Input tensor shape: {x.shape}")

    # Create ONNX Runtime session
    sess = ort.InferenceSession(
        ONNX_MODEL_PATH.as_posix(),
        providers=["CPUExecutionProvider"],
    )

    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: x})
    logits = outputs[0][0]  # (num_classes,)

    probs = softmax(logits)
    top_k = min(top_k, num_classes)
    top_indices = np.argsort(probs)[::-1][:top_k]

    print(f"[INFO] Top-{top_k} predictions for {image_path.name}:")
    for rank, idx in enumerate(top_indices, start=1):
        class_name = class_names[idx]
        prob = probs[idx]
        print(f"  #{rank}: idx={idx:2d}, class={class_name}, prob={prob:.4f}")


if __name__ == "__main__":
    # Image path: use CLI arg if provided, otherwise fallback to DEFAULT_IMAGE_PATH
    if len(sys.argv) > 1:
        img_path = Path(sys.argv[1])
    else:
        img_path = DEFAULT_IMAGE_PATH

    print(f"[INFO] Using image: {img_path}")
    run_onnx_inference(img_path, top_k=5)
