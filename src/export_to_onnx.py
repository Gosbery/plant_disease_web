"""
Export trained EfficientNet-B0 classifier to ONNX.

This script is designed for the plant_disease project and assumes:
- The script lives under ./src/.
- Trained checkpoints are stored under ../models/.
- Checkpoints were saved via save_model_with_metadata(), i.e.:
    {
        'model_state_dict': ...,
        'history': ...,
        'num_classes': int,
        'class_to_idx': dict,
        'model_name': str,
    }
- The classifier backbone is torchvision.models.efficientnet_b0
  with the final linear layer replaced by a num_classes-way head.
"""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Project root is the parent directory of src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory where .pth checkpoints are stored
MODEL_DIR = PROJECT_ROOT / "models"

# Which checkpoint to export
CHECKPOINT_NAME = "efficientnet_b0_complete.pth"
CHECKPOINT_PATH = MODEL_DIR / CHECKPOINT_NAME

# Output ONNX file name
ONNX_NAME = "efficientnet_b0.onnx"
ONNX_OUTPUT_PATH = MODEL_DIR / ONNX_NAME

# Input tensor size used during training (C, H, W)
INPUT_SHAPE = (3, 224, 224)


# -----------------------------------------------------------------------------
# Model definition – mirrors training-time architecture
# -----------------------------------------------------------------------------

def build_efficientnet_b0(num_classes: int) -> nn.Module:
    """
    Construct EfficientNet-B0 classifier with a num_classes-way head.

    Training-time setup:
    - torchvision.models.efficientnet_b0(weights=None)
    - classifier[1] replaced by Linear(in_features, num_classes)
    """
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


# -----------------------------------------------------------------------------
# Checkpoint loading and ONNX export
# -----------------------------------------------------------------------------

def load_checkpoint(checkpoint_path: Path, device: str = "cpu") -> nn.Module:
    """
    Load a training checkpoint saved via save_model_with_metadata() and
    reconstruct the EfficientNet-B0 classifier on the given device.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"[INFO] Loading checkpoint from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint format mismatch: expected a dict with key 'model_state_dict'."
        )

    state_dict = checkpoint["model_state_dict"]

    if "num_classes" not in checkpoint:
        raise ValueError("Checkpoint is missing 'num_classes'; cannot rebuild classifier.")

    num_classes = int(checkpoint["num_classes"])
    print(f"[INFO] num_classes = {num_classes}")

    model = build_efficientnet_b0(num_classes=num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print("[INFO] Model loaded and set to eval()")
    return model


def export_to_onnx():
    """
    Load the trained EfficientNet-B0 classifier and export it to ONNX format.

    Exported graph:
    - Input  : float32 tensor of shape (N, 3, 224, 224)
    - Output : float32 tensor of shape (N, num_classes) containing logits
    """
    device = "cpu"

    model = load_checkpoint(CHECKPOINT_PATH, device=device)

    # Dummy input with the same shape as training input
    c, h, w = INPUT_SHAPE
    dummy_input = torch.randn(1, c, h, w, device=device)

    # Ensure output directory exists
    ONNX_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Exporting ONNX model to: {ONNX_OUTPUT_PATH}")

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_OUTPUT_PATH.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    print("[INFO] ONNX export finished successfully.")
    print(f"[DONE] Saved ONNX model to: {ONNX_OUTPUT_PATH}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    export_to_onnx()
