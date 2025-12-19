# sam3_core.py
# Model loading + caching for SAM3 (Docker + A10G optimized)
# No ZeroGPU, pure CUDA management

import torch
import gc
import time
import logging
from transformers import (
    Sam3Model, Sam3Processor,
    Sam3TrackerModel, Sam3TrackerProcessor,
    Sam3VideoModel, Sam3VideoProcessor,
    Sam3TrackerVideoModel, Sam3TrackerVideoProcessor,
)

# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Device + performance config
# =============================================================================

def get_device() -> str:
    """Detect best available device."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

device = get_device()

# Performance optimizations for A10G / CUDA
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    logger.info("🚀 SAM3 Core initialized")
    logger.info(f"🖥️  Device: {device}")
    logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    logger.info("⚡ TF32 + cuDNN benchmark enabled")
else:
    logger.warning("⚠️  CUDA not available, running on CPU")

# =============================================================================
# Model cache
# =============================================================================

MODELS: dict[str, tuple[torch.nn.Module, object]] = {}
LAST_REQUEST_TIME: dict[str, float] = {}

# =============================================================================
# GPU Management
# =============================================================================

def get_gpu_memory_info() -> dict:
    """Get current GPU memory usage."""
    if not torch.cuda.is_available():
        return {"available": False}
    
    return {
        "available": True,
        "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
        "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
    }

def cleanup_gpu_memory():
    """Manual GPU memory cleanup."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("🧹 GPU memory cleaned")

def force_cleanup():
    """
    Force cleanup of all models and GPU memory.
    Use sparingly - mainly for manual intervention.
    """
    global MODELS
    if MODELS:
        logger.info("🧹 Force cleanup: clearing all models")
        MODELS.clear()
        LAST_REQUEST_TIME.clear()
        cleanup_gpu_memory()

# =============================================================================
# Model loader
# =============================================================================

def get_model(kind: str):
    """
    Load and cache SAM3 models with native GPU management.
    
    Supported kinds:
      - image_text: Text-based image segmentation
      - image_tracker: Point/box-based image segmentation
      - video_text: Text-based video tracking
      - video_tracker: Point-based video tracking
    
    Returns:
        Tuple[model, processor]: Loaded model and processor
    """
    
    LAST_REQUEST_TIME[kind] = time.time()
    
    # Return cached model if available
    if kind in MODELS:
        logger.debug(f"♻️  Using cached model: {kind}")
        return MODELS[kind]
    
    logger.info(f"⏳ Loading SAM3 model: {kind}")
    mem_before = get_gpu_memory_info()
    start_time = time.time()
    
    try:
        # Load model based on kind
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
        
        # Move model to device with appropriate dtype
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = model.to(device, dtype=dtype)
        model.eval()
        
        # Disable gradients for inference
        for param in model.parameters():
            param.requires_grad = False
        
        # Performance optimization: torch.compile for faster inference
        # First request will be slower (compilation), but subsequent requests will be 15-20% faster
        if device == "cuda" and hasattr(torch, "compile"):
            try:
                logger.info(f"⚡ Compiling model with torch.compile (mode=reduce-overhead)...")
                model = torch.compile(model, mode="reduce-overhead")
                logger.info(f"✅ Model compiled successfully")
            except Exception as e:
                logger.warning(f"⚠️  torch.compile failed (may not be available): {e}")
                # Continue without compilation
        
        # Cache the model
        MODELS[kind] = (model, processor)
        
        elapsed = time.time() - start_time
        mem_after = get_gpu_memory_info()
        
        logger.info(f"✅ {kind} loaded in {elapsed:.2f}s")
        logger.info(f"   dtype={dtype}, device={device}")
        
        if mem_after.get("available"):
            mem_used = mem_after["allocated_gb"] - mem_before.get("allocated_gb", 0)
            logger.info(f"   VRAM used: {mem_used:.2f} GB")
            logger.info(f"   VRAM total: {mem_after['allocated_gb']:.2f} / {mem_after['total_gb']:.2f} GB")
        
        return MODELS[kind]
    
    except Exception as e:
        logger.error(f"❌ Failed to load model {kind}: {e}")
        raise

# =============================================================================
# Context manager for GPU operations
# =============================================================================

class GPUContext:
    """
    Context manager for GPU operations.
    Ensures proper cleanup after inference.
    """
    
    def __init__(self, model_kind: str):
        self.model_kind = model_kind
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        logger.debug(f"🎬 Starting GPU operation: {self.model_kind}")
        return get_model(self.model_kind)
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        logger.debug(f"🎬 GPU operation completed in {elapsed:.2f}s")
        
        # Optional: cleanup after each operation (trade-off: speed vs memory)
        # Uncomment if running into OOM issues
        # cleanup_gpu_memory()
        
        return False  # Don't suppress exceptions

# =============================================================================
# Utility functions
# =============================================================================

def get_model_info() -> dict:
    """Get information about loaded models."""
    return {
        "loaded_models": list(MODELS.keys()),
        "model_count": len(MODELS),
        "last_request_times": {
            k: time.time() - v for k, v in LAST_REQUEST_TIME.items()
        },
        "gpu_memory": get_gpu_memory_info(),
    }

def warmup_model(kind: str):
    """
    Warmup a model by loading it into memory.
    Useful for reducing first-request latency.
    """
    logger.info(f"🔥 Warming up model: {kind}")
    get_model(kind)
