# sam3_core.py
# Model loading + caching for SAM3 (ZeroGPU + H200 safe)

import torch
import gc
import time
from transformers import (
    Sam3Model, Sam3Processor,
    Sam3TrackerModel, Sam3TrackerProcessor,
    Sam3VideoModel, Sam3VideoProcessor,
    Sam3TrackerVideoModel, Sam3TrackerVideoProcessor,
)

# =============================================================================
# Device + performance config
# =============================================================================

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

device = get_device()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print("🚀 SAM3 Core initialized")
print(f"🖥️ Device: {device}")
print("⚡ TF32 + cuDNN benchmark enabled")

# =============================================================================
# Model cache
# =============================================================================

MODELS: dict[str, tuple[torch.nn.Module, object]] = {}
LAST_REQUEST_TIME: dict[str, float] = {}

# =============================================================================
# Utilities
# =============================================================================

def force_cleanup():
    """
    Manual cleanup ONLY.
    Do not call automatically on ZeroGPU.
    """
    global MODELS
    if MODELS:
        print("🧹 Manual model cleanup")
        MODELS.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# Model loader
# =============================================================================

def get_model(kind: str):
    """
    Load and cache SAM3 models safely.

    Supported kinds:
      - image_text
      - image_tracker
      - video_text
      - video_tracker
    """

    LAST_REQUEST_TIME[kind] = time.time()

    if kind in MODELS:
        return MODELS[kind]

    print(f"⏳ Loading SAM3 model: {kind}")

    if kind == "image_text":
        model = Sam3Model.from_pretrained("facebook/sam3")
        processor = Sam3Processor.from_pretrained("facebook/sam3")

    elif kind == "image_tracker":
        model = Sam3TrackerModel.from_pretrained("facebook/sam3")
        processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")

    elif kind == "video_text":
        model = Sam3VideoModel.from_pretrained("facebook/sam3")
        processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")

    elif kind == "video_tracker":
        model = Sam3TrackerVideoModel.from_pretrained("facebook/sam3")
        processor = Sam3TrackerVideoProcessor.from_pretrained("facebook/sam3")

    else:
        raise ValueError(f"Unknown SAM3 model kind: {kind}")

    # Move + optimize model
    model = model.to(device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.eval()

    MODELS[kind] = (model, processor)

    print(f"✅ {kind} ready (dtype={model.dtype}, device={device})")
    return MODELS[kind]
