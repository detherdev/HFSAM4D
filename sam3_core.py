# sam3_core.py
# Model loading + inference logic only
import torch
import gc
import numpy as np
import time
from transformers import (
    Sam3Model, Sam3Processor,
    Sam3TrackerModel, Sam3TrackerProcessor,
    Sam3VideoModel, Sam3VideoProcessor,
    Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
)

# ============================================================================
# H200 Performance Optimizations
# ============================================================================

# Enable TF32 for faster matmul on Ampere+ GPUs (20-30% speedup)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print("🚀 H200 Performance optimizations enabled:")
print("  ✅ TF32 matmul enabled")
print("  ✅ cuDNN benchmark mode enabled")

MODELS = {}
LAST_REQUEST_TIME = {}  # Track last use time for smart cleanup
device = "cuda"

print(f"🖥️ Configuration ZeroGPU active.")

def cleanup():
    """Force memory cleanup."""
    if MODELS:
        print("🧹 Nettoyage préventif mémoire...")
        MODELS.clear()
    gc.collect()
    torch.cuda.empty_cache()

def get_model(kind):
    """
    Load model with smart caching.
    On ZeroGPU, this happens inside the decorated function.
    
    Performance optimization: Keep models hot (don't cleanup between requests).
    """
    # Update last request time for this model
    LAST_REQUEST_TIME[kind] = time.time()
    
    # Return cached model if available
    if kind in MODELS:
        return MODELS[kind]

    # Only cleanup if we're loading a DIFFERENT model type
    # This keeps hot models in memory for better performance
    if MODELS and kind not in MODELS:
        print(f"🔄 Swapping model type, cleaning up...")
        cleanup()

    print(f"⏳ Chargement de {kind}...")
    
    try:
        # Use bfloat16 for ALL models on H200 (2x faster, 2x less VRAM)
        if kind == "image_text":
            model = Sam3Model.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
            processor = Sam3Processor.from_pretrained("facebook/sam3")

        elif kind == "image_tracker":
            model = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
            processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")

        elif kind == "video_text":
            model = Sam3VideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
            processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")

        elif kind == "video_tracker":
            model = Sam3TrackerVideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
            processor = Sam3TrackerVideoProcessor.from_pretrained("facebook/sam3")

        else:
            raise ValueError(f"Unknown model kind: {kind}")

        MODELS[kind] = (model, processor)
        print(f"✅ {kind} chargé (bfloat16).")
        return MODELS[kind]
        
    except Exception as e:
        print(f"❌ Erreur chargement : {e}")
        cleanup()
        raise e
