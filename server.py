# server.py
# Pure FastAPI server for SAM3 API (Docker deployment)
# No Gradio, no UI mounting, no schema hacks

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Literal, Union, Dict, Any
import base64, io, requests, os, tempfile, time
import logging

from PIL import Image
import numpy as np
import torch
import cv2

# ---------------------------------------------------------------------------
# Import SAM3 API + core
# ---------------------------------------------------------------------------

from sam3_api import (
    image_segment_api,
    image_segment_batch_api,
    video_track_text_api,
    video_track_points_api,
)
from sam3_core import MODELS, device, get_device
from sam3_stream import router as stream_router

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Performance (A10G optimized)
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    logger.info("🚀 CUDA optimizations enabled (TF32 + cuDNN benchmark)")

# ===========================================================================
# Pydantic Models (REST contract)
# ===========================================================================

OutputMode = Literal["rle", "png"]

class ImageRef(BaseModel):
    url: Optional[str] = None
    b64: Optional[str] = None

class VideoRef(BaseModel):
    url: Optional[str] = None
    b64: Optional[str] = None

class ImageSegmentRequest(BaseModel):
    image: ImageRef
    text: Optional[str] = None
    points: Optional[List[List[int]]] = None
    point_labels: Optional[List[int]] = None
    boxes: Optional[List[List[int]]] = None
    box_labels: Optional[List[int]] = None
    multimask: bool = False
    threshold: float = 0.5
    mask_threshold: float = 0.5
    return_semantic: bool = False
    output: OutputMode = "rle"

class ImageSegmentBatchRequest(BaseModel):
    images: List[ImageRef]
    texts: List[Optional[str]]
    threshold: float = 0.5
    mask_threshold: float = 0.5
    output: OutputMode = "rle"

class MaskRLE(BaseModel):
    size: List[int]
    counts: List[int]

class ImageSegmentResponse(BaseModel):
    masks: List[Union[MaskRLE, str]]
    boxes: Optional[List[List[int]]] = None
    scores: Optional[List[float]] = None
    semantic_mask: Optional[Union[MaskRLE, str]] = None

class HealthResponse(BaseModel):
    ok: bool
    model_loaded: bool
    device: str
    models_cached: List[str]
    gpu_available: bool
    gpu_memory_allocated: Optional[float] = None
    gpu_memory_reserved: Optional[float] = None

class ReadyResponse(BaseModel):
    ready: bool
    message: str

class VideoObjectPrompt(BaseModel):
    id: int
    points: List[List[int]]
    labels: List[int]

class VideoTrackTextRequest(BaseModel):
    video: VideoRef
    text: str
    max_frames: int = 0  # 0 = use all frames (up to loader cap)
    mask_threshold: float = 0.5  # Threshold for mask binarization

class VideoTrackPointsRequest(BaseModel):
    video: VideoRef
    objects: List[VideoObjectPrompt]
    max_frames: int = 0

class VideoFrameOutput(BaseModel):
    frame_idx: int
    object_ids: List[int]
    masks: List[MaskRLE]
    rendered_frame: Optional[str] = None

class VideoTrackResponse(BaseModel):
    frames: List[VideoFrameOutput]
    rendered_frames: Optional[List[str]] = None

# ===========================================================================
# Helpers
# ===========================================================================

def _load_image(ref: ImageRef) -> Image.Image:
    """Load image from URL or base64."""
    try:
        if ref.url:
            r = requests.get(ref.url, timeout=30)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        if ref.b64:
            return Image.open(io.BytesIO(base64.b64decode(ref.b64))).convert("RGB")
        raise ValueError("image.url or image.b64 required")
    except Exception as e:
        logger.error(f"Failed to load image: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to load image: {str(e)}")

def _load_video(ref: VideoRef) -> List[np.ndarray]:
    """Load video from URL or base64."""
    try:
        video_bytes = (
            requests.get(ref.url, timeout=60).content
            if ref.url else base64.b64decode(ref.b64)
        )

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_bytes)
            path = f.name

        cap = cv2.VideoCapture(path)
        frames = []
        max_frames = 1000  # ~33 seconds at 30fps
        
        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        cap.release()
        os.unlink(path)
        
        if not frames:
            raise ValueError("No frames extracted from video")
        
        if len(frames) >= max_frames:
            logger.warning(f"Video truncated to {max_frames} frames to prevent OOM")
        
        return frames
    except Exception as e:
        logger.error(f"Failed to load video: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to load video: {str(e)}")

def _mask_to_rle(mask: Any) -> Dict[str, Any]:
    """Convert binary mask (torch or numpy) to RLE format."""
    # Safety check
    assert isinstance(mask, (np.ndarray, torch.Tensor)), f"Expected numpy array or torch tensor, got {type(mask)}"

    # Ensure mask is a numpy array
    if torch.is_tensor(mask):
        # Convert bfloat16 or other formats to float32 before numpy
        if mask.dtype == torch.bfloat16:
            mask = mask.float()
        mask = mask.detach().cpu().numpy()
    
    mask = np.asarray(mask)
    
    # Squeeze singleton dimensions (SAM3 video masks can be 3D/4D)
    while mask.ndim > 2:
        mask = np.squeeze(mask, axis=0)
    
    # Binarize
    m = (mask > 0).astype(np.uint8)
    
    if m.ndim != 2:
        raise ValueError(f"Mask must be 2D after squeeze, got shape {m.shape}")
    
    h, w = m.shape
    flat = m.flatten(order="C")
    
    counts, run, val = [], 0, 0
    for px in flat:
        if px == val:
            run += 1
        else:
            counts.append(run)
            run, val = 1, px
    counts.append(run)
    return {"size": [h, w], "counts": counts}

def color_for_id(obj_id: int):
    """Stable bright color per object ID for high visibility."""
    # Use predefined bright, saturated colors instead of random
    bright_colors = [
        (255, 0, 255),    # Bright Magenta
        (0, 255, 255),    # Bright Cyan
        (255, 255, 0),    # Bright Yellow
        (255, 0, 0),      # Bright Red
        (0, 255, 0),      # Bright Green
        (255, 128, 0),    # Bright Orange
        (128, 0, 255),    # Bright Purple
        (0, 255, 128),    # Bright Spring Green
    ]
    return np.array(bright_colors[obj_id % len(bright_colors)], dtype=np.uint8)

def overlay_mask(frame: np.ndarray, mask, color, alpha=0.9):
    """
    Blends a mask onto an RGB frame.
    
    Args:
        frame: (H, W, 3) uint8 RGB frame
        mask: torch.Tensor or np.ndarray, any SAM3 shape
        color: (3,) uint8 RGB color
        alpha: float blending factor
    """
    # Normalize mask to numpy
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()
    
    mask = np.asarray(mask)
    
    # Squeeze singleton dimensions (CRITICAL for SAM3 - can be 3D, 4D, 5D)
    while mask.ndim > 2:
        mask = np.squeeze(mask, axis=0)
    
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D after squeeze, got {mask.shape}")
    
    # Ensure boolean
    mask = mask > 0
    
    H, W, _ = frame.shape
    
    # Resize to frame resolution
    mask = cv2.resize(
        mask.astype(np.uint8),
        (W, H),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    
    overlay = frame.copy()
    
    # SAFE per-channel boolean indexing
    overlay[mask, 0] = (1 - alpha) * overlay[mask, 0] + alpha * color[0]
    overlay[mask, 1] = (1 - alpha) * overlay[mask, 1] + alpha * color[1]
    overlay[mask, 2] = (1 - alpha) * overlay[mask, 2] + alpha * color[2]
    
    return overlay.astype(np.uint8)

def frame_to_base64_png(frame: np.ndarray) -> str:
    """Encodes an RGB frame to a base64 PNG string."""
    _, buf = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")

def _convert_masks(masks):
    """Convert masks to RLE format."""
    out = []
    for m in masks:
        # Convert tensor to numpy, handling bfloat16
        if hasattr(m, "cpu"):
            # Convert to float32 first to avoid bfloat16 issues
            if hasattr(m, 'dtype') and 'bfloat16' in str(m.dtype):
                m = m.float()
            arr = m.cpu().numpy()
        else:
            arr = np.array(m)
        
        out.append(_mask_to_rle(arr.squeeze()))
    return out

# ===========================================================================
# FastAPI App
# ===========================================================================

app = FastAPI(
    title="SAM3 Segmentation Service",
    description="Production-ready API for Meta's Segment Anything Model 3 (SAM3)",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Mount WebRTC streaming router
app.include_router(stream_router)

# ===========================================================================
# Health & Readiness Probes
# ===========================================================================

@app.get("/", include_in_schema=False)
def root():
    """Root endpoint - HTML landing page for HF Spaces."""
    from fastapi.responses import HTMLResponse
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SAM3 Segmentation API</title>
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .container {
                background: rgba(255, 255, 255, 0.95);
                padding: 40px;
                border-radius: 20px;
                color: #333;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            }
            h1 { color: #667eea; margin-bottom: 10px; }
            .subtitle { color: #666; margin-bottom: 30px; }
            .endpoint {
                background: #f5f5f5;
                padding: 15px;
                margin: 10px 0;
                border-radius: 10px;
                border-left: 4px solid #667eea;
            }
            a {
                color: #667eea;
                text-decoration: none;
                font-weight: 600;
            }
            a:hover { text-decoration: underline; }
            .badge {
                display: inline-block;
                background: #4CAF50;
                color: white;
                padding: 5px 15px;
                border-radius: 20px;
                font-size: 14px;
                margin-bottom: 20px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎯 SAM3 Segmentation API</h1>
            <p class="subtitle">Production-ready API for Meta's Segment Anything Model 3</p>
            <div class="badge">✅ Running on NVIDIA A10G</div>
            
            <h2>📚 Documentation</h2>
            <div class="endpoint">
                <strong>Interactive API Docs:</strong> <a href="/docs">/docs</a>
            </div>
            <div class="endpoint">
                <strong>ReDoc:</strong> <a href="/redoc">/redoc</a>
            </div>
            <div class="endpoint">
                <strong>OpenAPI Schema:</strong> <a href="/openapi.json">/openapi.json</a>
            </div>
            
            <h2>🔌 API Endpoints</h2>
            <div class="endpoint">
                <strong>Health Check:</strong> <a href="/health">/health</a>
            </div>
            <div class="endpoint">
                <strong>Image Segmentation:</strong> POST /v1/image/segment
            </div>
            <div class="endpoint">
                <strong>Batch Processing:</strong> POST /v1/image/segment/batch
            </div>
            <div class="endpoint">
                <strong>Video Tracking (Text):</strong> POST /v1/video/track_text
            </div>
            <div class="endpoint">
                <strong>Video Tracking (Points):</strong> POST /v1/video/track_points
            </div>
            <div class="endpoint">
                <strong>WebRTC Streaming:</strong> POST /v1/stream/webrtc/offer
            </div>
            
            <h2>🚀 Quick Test</h2>
            <pre style="background: #2d2d2d; color: #f8f8f2; padding: 15px; border-radius: 5px; overflow-x: auto;">
curl -X POST https://daveyri-samx.hf.space/v1/image/segment \\
  -H "Content-Type: application/json" \\
  -d '{
    "image": {"url": "https://example.com/image.jpg"},
    "text": "person"
  }'</pre>
            
            <p style="margin-top: 30px; text-align: center; color: #999;">
                Built with FastAPI + Docker | No Gradio | Pure API
            </p>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """
    Health check endpoint for container orchestration.
    Returns service status, GPU info, and loaded models.
    """
    gpu_available = torch.cuda.is_available()
    gpu_mem_allocated = None
    gpu_mem_reserved = None
    
    if gpu_available:
        gpu_mem_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        gpu_mem_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
    
    return {
        "ok": True,
        "model_loaded": len(MODELS) > 0,
        "device": device,
        "models_cached": list(MODELS.keys()),
        "gpu_available": gpu_available,
        "gpu_memory_allocated": gpu_mem_allocated,
        "gpu_memory_reserved": gpu_mem_reserved,
    }

@app.get("/ready", response_model=ReadyResponse, tags=["Health"])
def ready():
    """
    Readiness probe for Kubernetes/Docker orchestration.
    Returns ready=True when service can accept requests.
    """
    try:
        # Check if we can access GPU
        if torch.cuda.is_available():
            _ = torch.cuda.device_count()
        return {"ready": True, "message": "Service is ready"}
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        return {"ready": False, "message": f"Service not ready: {str(e)}"}

# ===========================================================================
# REST API (v1)
# ===========================================================================

@app.get("/v1/health", response_model=HealthResponse, tags=["API v1"])
def v1_health():
    """Legacy health endpoint for backwards compatibility."""
    return health()

@app.post("/v1/image/segment", response_model=ImageSegmentResponse, tags=["API v1"])
async def image_segment(req: ImageSegmentRequest):
    """
    Unified image segmentation endpoint.
    
    Supports:
    - Text prompts (open-vocabulary)
    - Point prompts (positive/negative)
    - Box prompts (positive/negative)
    - Mixed prompts (combine all types)
    - Multi-object detection
    - Semantic segmentation (optional)
    """
    start_time = time.time()
    
    try:
        image = _load_image(req.image)
        
        # Clean up empty arrays/None values
        params = req.model_dump(exclude={"image", "output"})
        
        # Remove empty or None values to avoid processor errors
        if not params.get("text"):
            params["text"] = None
        if not params.get("points") or len(params.get("points", [])) == 0:
            params["points"] = None
            params["point_labels"] = None
        if not params.get("boxes") or len(params.get("boxes", [])) == 0:
            params["boxes"] = None
            params["box_labels"] = None
        
        logger.info(f"Processing image segmentation: text={params.get('text')}, points={bool(params.get('points'))}, boxes={bool(params.get('boxes'))}")
        
        res = image_segment_api(**params, image=image)

        # Convert boxes to integers and validate (they come as float tensors, sometimes negative)
        boxes = res.get("boxes")
        masks = res["masks"]
        scores = res.get("scores")
        
        if boxes is not None:
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu().numpy()
            
            # Filter out invalid boxes and their corresponding masks/scores
            valid_indices = []
            valid_boxes = []
            
            for i, box in enumerate(boxes):
                # Convert to integers and clamp to valid range
                # Handle different box formats (might have more than 4 coords)
                coords = [max(0, int(coord)) for coord in box]
                
                # Ensure we have at least 4 coordinates
                if len(coords) < 4:
                    logger.warning(f"Filtered out box with insufficient coords: {box}")
                    continue
                
                # Take first 4 coordinates (x1, y1, x2, y2)
                x1, y1, x2, y2 = coords[:4]
                
                # Skip invalid boxes (negative coords, zero area, or reversed coords)
                if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                    valid_boxes.append([x1, y1, x2, y2])
                    valid_indices.append(i)
                else:
                    logger.warning(f"Filtered out invalid box: {box}")
            
            boxes = valid_boxes if valid_boxes else None
            
            # Filter masks and scores to match valid boxes
            if valid_indices and len(valid_indices) < len(masks):
                masks = [masks[i] for i in valid_indices]
                if scores is not None:
                    if hasattr(scores, "cpu"):
                        scores = scores.cpu().numpy()
                    scores = [float(scores[i]) for i in valid_indices]
        
        # Convert scores to floats
        if scores is not None:
            if hasattr(scores, "cpu"):
                scores = scores.cpu().numpy()
            scores = [float(s) for s in scores]

        response = {
            "masks": _convert_masks(masks),
            "boxes": boxes,
            "scores": scores,
        "semantic_mask": (
            _mask_to_rle(res["semantic_mask"])
            if res.get("semantic_mask") is not None
            else None
        ),
    }

        elapsed = time.time() - start_time
        logger.info(f"Image segmentation completed in {elapsed:.2f}s, found {len(response['masks'])} masks")
        
        return response
    except Exception as e:
        logger.error(f"Image segmentation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/image/segment/batch", response_model=List[ImageSegmentResponse], tags=["API v1"])
async def image_segment_batch(req: ImageSegmentBatchRequest):
    """
    Batch image segmentation for improved throughput.
    Process multiple images with text prompts in a single request.
    """
    start_time = time.time()
    
    try:
        images = [_load_image(i) for i in req.images]
        
        # Ensure texts list matches images length
        texts = req.texts if req.texts else [None] * len(images)
        if len(texts) < len(images):
            texts.extend([None] * (len(images) - len(texts)))
        
        logger.info(f"Processing batch segmentation: {len(images)} images, {sum(1 for t in texts if t)} with text prompts")
        
        results = image_segment_batch_api(
            images, texts, req.threshold, req.mask_threshold
        )

        response = []
        for r in results:
            boxes = r.get("boxes")
            masks = r["masks"]
            scores = r.get("scores")
            
            # Convert boxes to integers and validate
            if boxes is not None:
                if hasattr(boxes, "cpu"):
                    boxes = boxes.cpu().numpy()
                
                # Filter out invalid boxes
                valid_indices = []
                valid_boxes = []
                
                for i, box in enumerate(boxes):
                    # Handle different box formats
                    coords = [max(0, int(coord)) for coord in box]
                    
                    if len(coords) < 4:
                        continue
                    
                    # Take first 4 coordinates
                    x1, y1, x2, y2 = coords[:4]
                    
                    if x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1:
                        valid_boxes.append([x1, y1, x2, y2])
                        valid_indices.append(i)
                
                boxes = valid_boxes if valid_boxes else None
                
                # Filter masks and scores
                if valid_indices and len(valid_indices) < len(masks):
                    masks = [masks[i] for i in valid_indices]
                    if scores is not None:
                        if hasattr(scores, "cpu"):
                            scores = scores.cpu().numpy()
                        scores = [float(scores[i]) for i in valid_indices]
            
            # Convert scores to floats
            if scores is not None:
                if hasattr(scores, "cpu"):
                    scores = scores.cpu().numpy()
                scores = [float(s) for s in scores]
            
            response.append({
                "masks": _convert_masks(masks),
                "boxes": boxes,
                "scores": scores,
            "semantic_mask": None,
            })
        
        elapsed = time.time() - start_time
        logger.info(f"Batch segmentation completed in {elapsed:.2f}s")
        
        return response
    except Exception as e:
        logger.error(f"Batch segmentation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/video/track_text", response_model=VideoTrackResponse, tags=["API v1"])
async def video_track_text(req: VideoTrackTextRequest):
    """
    Text-based video tracking.
    Track all instances of a concept through video frames.
    """
    start_time = time.time()
    
    try:
        frames = _load_video(req.video)
        max_frames = req.max_frames if req.max_frames > 0 else len(frames)
        logger.info(f"Processing video text tracking: {len(frames)} frames, text='{req.text}', max_frames={max_frames}, threshold={req.mask_threshold}")
        
        outputs = video_track_text_api(frames, req.text, max_frames, req.mask_threshold)

        # Option A: Server-side rendering with mask overlays
        rendered_frames = []
        frames_out = []

        for frame_idx in sorted(outputs.keys()):
            out = outputs[frame_idx]
            base_frame = frames[frame_idx].copy()
            
            # Extract lists explicitly (prevents unpacking bugs)
            object_ids = out["object_ids"]
            masks = out["masks"]
            
            # Sanity check
            assert len(object_ids) == len(masks), f"Mismatch: {len(object_ids)} IDs vs {len(masks)} masks"
            
            # Overlay each object's mask with a unique color
            for obj_id, mask_t in zip(object_ids, masks):
                color = color_for_id(obj_id)
                base_frame = overlay_mask(base_frame, mask_t, color)
            
            # DEBUG: Add frame number watermark to prove frames are updating
            cv2.putText(
                base_frame, 
                f"Frame: {frame_idx}", 
                (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, 
                (255, 0, 0), 
                3
            )
            
            rendered_b64 = frame_to_base64_png(base_frame)
            rendered_frames.append(rendered_b64)
            
            frames_out.append({
                "frame_idx": frame_idx,
                "object_ids": object_ids,
                "masks": [_mask_to_rle(m) for m in masks],
                "rendered_frame": rendered_b64,
            })

        response = {
            "frames": frames_out,
            "rendered_frames": rendered_frames,
        }
        
        elapsed = time.time() - start_time
        frame_indices = [f['frame_idx'] for f in response['frames']]
        logger.info(f"Video text tracking completed in {elapsed:.2f}s")
        logger.info(f"  Total frames: {len(frame_indices)}, range: [{min(frame_indices) if frame_indices else 0}..{max(frame_indices) if frame_indices else 0}]")  # Log first 10
        
        return response
    except Exception as e:
        logger.error(f"Video text tracking failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/video/track_points", response_model=VideoTrackResponse, tags=["API v1"])
async def video_track_points(req: VideoTrackPointsRequest):
    """
    Multi-object video tracking with visual prompts.
    Track multiple objects with stable IDs across frames.
    """
    start_time = time.time()
    
    try:
        frames = _load_video(req.video)
        logger.info(f"Processing video point tracking: {len(frames)} frames, {len(req.objects)} objects")
        
        results = video_track_points_api(
            frames,
            [o.model_dump() for o in req.objects],
            req.max_frames,
        )

        # Option A: Server-side rendering with mask overlays
        rendered_frames = []
        frames_out = []

        for frame_idx in sorted(results.keys()):
            out = results[frame_idx]
            base_frame = frames[frame_idx].copy()
            
            # Extract lists explicitly (prevents unpacking bugs)
            object_ids = out["object_ids"]
            masks = out["masks"]
            
            # Sanity check
            assert len(object_ids) == len(masks), f"Mismatch: {len(object_ids)} IDs vs {len(masks)} masks"
            
            # Overlay each object's mask with a unique color
            for obj_id, mask_t in zip(object_ids, masks):
                color = color_for_id(obj_id)
                base_frame = overlay_mask(base_frame, mask_t, color)
            
            # DEBUG: Add frame number watermark to prove frames are updating
            cv2.putText(
                base_frame, 
                f"Frame: {frame_idx}", 
                (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, 
                (255, 0, 0), 
                3
            )
            
            rendered_b64 = frame_to_base64_png(base_frame)
            rendered_frames.append(rendered_b64)
            
            frames_out.append({
                "frame_idx": frame_idx,
                "object_ids": object_ids,
                "masks": [_mask_to_rle(m) for m in masks],
                "rendered_frame": rendered_b64,
            })

        response = {
            "frames": frames_out,
            "rendered_frames": rendered_frames,
        }

        elapsed = time.time() - start_time
        logger.info(f"Video point tracking completed in {elapsed:.2f}s, tracked {len(response['frames'])} frames")
        
        return response
    except Exception as e:
        logger.error(f"Video point tracking failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ===========================================================================
# Startup / Shutdown
# ===========================================================================

@app.on_event("startup")
async def startup_event():
    """Log startup information."""
    logger.info("=" * 60)
    logger.info("🚀 SAM3 Segmentation API Starting")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    logger.info("=" * 60)

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("🛑 SAM3 Segmentation API Shutting Down")
    
    # Cleanup WebRTC sessions
    from sam3_stream import cleanup_all_sessions
    await cleanup_all_sessions()
    
    # Cleanup is handled automatically by PyTorch

# ===========================================================================
# Local run
# ===========================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=7860, log_level="info")

