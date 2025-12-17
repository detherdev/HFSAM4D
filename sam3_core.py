# sam3_core.py
# Model loading + inference logic only
import torch
import gc
import numpy as np
from transformers import (
    Sam3Model, Sam3Processor,
    Sam3TrackerModel, Sam3TrackerProcessor,
    Sam3VideoModel, Sam3VideoProcessor,
    Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
)

MODELS = {}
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
    """Load model. On ZeroGPU, this happens inside the decorated function."""
    if kind in MODELS:
        return MODELS[kind]

    cleanup()

    print(f"⏳ Chargement de {kind}...")
    
    try:
        if kind == "image_text":
            model = Sam3Model.from_pretrained("facebook/sam3").to(device)
            processor = Sam3Processor.from_pretrained("facebook/sam3")

        elif kind == "image_tracker":
            model = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device)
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
        print(f"✅ {kind} chargé.")
        return MODELS[kind]
        
    except Exception as e:
        print(f"❌ Erreur chargement : {e}")
        cleanup()
        raise e
