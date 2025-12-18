# server.py
# FastAPI server with OpenAPI + mounted Gradio UI
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Union, Dict, Any
import base64
import io
import requests
from PIL import Image
import numpy as np
import torch
import spaces

# Import Gradio demo
from app import demo

# Import API functions
from sam3_api import image_segment_api, image_segment_batch_api, video_track_text_api, video_track_points_api
from sam3_core import MODELS, device
import cv2

# ============================================================================
# H200 Performance Optimizations
# ============================================================================

# Enable TF32 for faster matmul on Ampere+ GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print("🚀 H200 Performance optimizations enabled (TF32 + cuDNN benchmark)")

# ============================================================================
# Pydantic Models (OpenAPI Schema)
# ============================================================================

OutputMode = Literal["rle", "png"]

class ImageRef(BaseModel):
    """Image reference - either URL or base64."""
    url: Optional[str] = Field(None, description="Publicly accessible image URL")
    b64: Optional[str] = Field(None, description="Base64-encoded image bytes (no data: prefix)")

class VideoRef(BaseModel):
    """Video reference - either URL or base64."""
    url: Optional[str] = Field(None, description="Publicly accessible video URL")
    b64: Optional[str] = Field(None, description="Base64-encoded video bytes (no data: prefix)")

class ImageSegmentRequest(BaseModel):
    """Request for unified image segmentation."""
    image: ImageRef
    text: Optional[str] = Field(None, description="Text prompt (e.g., 'cat', 'person')")
    
    points: Optional[List[List[int]]] = Field(None, description="[[x,y],...] pixel coordinates")
    point_labels: Optional[List[int]] = Field(None, description="1=positive, 0=negative")
    
    boxes: Optional[List[List[int]]] = Field(None, description="[[x1,y1,x2,y2],...] XYXY boxes")
    box_labels: Optional[List[int]] = Field(None, description="1=positive include, 0=negative exclude")
    
    multimask: bool = Field(False, description="Return multiple masks for ambiguous cases")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Confidence threshold")
    mask_threshold: float = Field(0.5, ge=0.0, le=1.0, description="Mask binarization threshold")
    return_semantic: bool = Field(False, description="Return semantic segmentation mask")
    
    output: OutputMode = Field("rle", description="Output format: 'rle' (COCO RLE) or 'png' (base64)")

class ImageSegmentBatchRequest(BaseModel):
    """Request for batch image segmentation."""
    images: List[ImageRef] = Field(..., min_length=1, description="List of images to segment")
    texts: List[Optional[str]] = Field(..., min_length=1, description="Text prompts (one per image)")
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    mask_threshold: float = Field(0.5, ge=0.0, le=1.0)
    output: OutputMode = Field("rle")

class MaskRLE(BaseModel):
    """COCO-style RLE mask."""
    size: List[int] = Field(..., description="[height, width]")
    counts: List[int] = Field(..., description="Run-length encoded mask (simple format)")

class ImageSegmentResponse(BaseModel):
    """Response from image segmentation."""
    masks: List[Union[MaskRLE, str]] = Field(..., description="Masks as RLE or base64 PNG")
    boxes: Optional[List[List[int]]] = Field(None, description="Bounding boxes [[x1,y1,x2,y2],...]")
    scores: Optional[List[float]] = Field(None, description="Confidence scores")
    semantic_mask: Optional[Union[MaskRLE, str]] = Field(None, description="Semantic segmentation mask")

class HealthResponse(BaseModel):
    """Health check response."""
    ok: bool
    model_loaded: bool
    device: str
    models_cached: List[str]

class VideoObjectPrompt(BaseModel):
    """Object prompt for video tracking."""
    id: int = Field(..., ge=1, description="Unique object ID (≥1)")
    points: List[List[int]] = Field(..., min_length=1, description="[[x,y],...] coordinates")
    labels: List[int] = Field(..., min_length=1, description="1=foreground, 0=background")

class VideoTrackTextRequest(BaseModel):
    """Request for text-based video tracking."""
    video: VideoRef
    text: str = Field(..., description="Text prompt")
    max_frames: int = Field(50, ge=1, description="Maximum frames to process")

class VideoTrackPointsRequest(BaseModel):
    """Request for point-based video tracking."""
    video: VideoRef
    objects: List[VideoObjectPrompt] = Field(..., min_length=1, description="Objects to track")
    max_frames: int = Field(0, ge=0, description="Max frames (0 = all frames)")

class VideoFrameOutput(BaseModel):
    """Output for a single video frame."""
    frame_idx: int
    object_ids: Optional[List[int]] = None
    boxes: Optional[List[List[int]]] = None
    scores: Optional[List[float]] = None
    masks: Optional[Dict[str, Any]] = None

class VideoTrackResponse(BaseModel):
    """Response from video tracking."""
    frames: List[VideoFrameOutput]

# ============================================================================
# Helper Functions
# ============================================================================

def _load_image(ref: ImageRef) -> Image.Image:
    """Load image from URL or base64."""
    if ref.url:
        r = requests.get(ref.url, timeout=30)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    if ref.b64:
        raw = base64.b64decode(ref.b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise ValueError("image.url or image.b64 required")

def _load_video(ref: VideoRef) -> List[np.ndarray]:
    """Load video frames from URL or base64."""
    import tempfile
    
    # Download or decode video to temp file
    if ref.url:
        r = requests.get(ref.url, timeout=60)
        r.raise_for_status()
        video_bytes = r.content
    elif ref.b64:
        video_bytes = base64.b64decode(ref.b64)
    else:
        raise ValueError("video.url or video.b64 required")
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        temp_path = f.name
    
    # Extract frames
    cap = cv2.VideoCapture(temp_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    
    # Clean up temp file
    import os
    os.unlink(temp_path)
    
    return frames

def _mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """Convert mask to COCO-style RLE (simple format)."""
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    h, w = m.shape
    
    # Simple run-length encoding (row-major order)
    counts = []
    flat = m.flatten(order="C")
    run_val = 0
    run_len = 0
    
    for px in flat:
        if px == run_val:
            run_len += 1
        else:
            counts.append(run_len)
            run_val = px
            run_len = 1
    counts.append(run_len)
    
    return {"size": [h, w], "counts": counts}

def _mask_to_png_b64(mask: np.ndarray) -> str:
    """Convert mask to base64-encoded PNG."""
    img = Image.fromarray((mask.astype(np.uint8) * 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _convert_masks(masks, output_mode: str) -> List[Union[Dict, str]]:
    """Convert masks to requested output format."""
    result = []
    for m in masks:
        m_np = m.cpu().numpy() if hasattr(m, "cpu") else np.array(m)
        if m_np.ndim > 2:
            m_np = m_np.squeeze()
        
        if output_mode == "rle":
            result.append(_mask_to_rle(m_np))
        else:  # png
            result.append(_mask_to_png_b64(m_np))
    
    return result

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="SAM3 Segmentation Service",
    version="1.0.0",
    description="""
    Production-ready SAM3 segmentation API with:
    - Unified image segmentation (text, points, boxes, mixed prompts)
    - Batch processing
    - Video tracking (text and visual)
    - Multi-object tracking
    - Streaming inference
    
    Optimized for H200 GPU with ZeroGPU integration.
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/v1/health", response_model=HealthResponse, tags=["Health"])
def health():
    """
    Health check endpoint.
    Returns service status and loaded models.
    """
    return {
        "ok": True,
        "model_loaded": len(MODELS) > 0,
        "device": device,
        "models_cached": list(MODELS.keys())
    }

@spaces.GPU
@app.post("/v1/image/segment", response_model=ImageSegmentResponse, tags=["Image"])
def image_segment(req: ImageSegmentRequest):
    """
    Unified image segmentation endpoint.
    
    Supports:
    - Text prompts: "cat", "person", etc.
    - Point prompts: [[x, y], ...] with labels [1, 0, ...]
    - Box prompts: [[x1, y1, x2, y2], ...] with labels
    - Mixed prompts: combine text + points + boxes
    
    Returns masks in RLE or PNG format.
    """
    try:
        # Load image
        image = _load_image(req.image)
        
        # Run segmentation
        res = image_segment_api(
            image=image,
            text=req.text,
            points=req.points,
            point_labels=req.point_labels,
            boxes=req.boxes,
            box_labels=req.box_labels,
            multimask=req.multimask,
            threshold=req.threshold,
            mask_threshold=req.mask_threshold,
            return_semantic=req.return_semantic,
        )
        
        # Convert masks to requested format
        out_masks = _convert_masks(res["masks"], req.output)
        
        # Convert semantic mask if present
        semantic_out = None
        if req.return_semantic and res.get("semantic_mask") is not None:
            sm = res["semantic_mask"]
            sm_np = sm.cpu().numpy() if hasattr(sm, "cpu") else np.array(sm)
            semantic_out = _mask_to_rle(sm_np) if req.output == "rle" else _mask_to_png_b64(sm_np)
        
        # Convert boxes and scores to lists
        boxes = res.get("boxes")
        if boxes is not None and hasattr(boxes, "tolist"):
            boxes = boxes.tolist()
        
        scores = res.get("scores")
        if scores is not None and hasattr(scores, "tolist"):
            scores = scores.tolist()
        
        return {
            "masks": out_masks,
            "boxes": boxes,
            "scores": scores,
            "semantic_mask": semantic_out,
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Segmentation failed: {str(e)}")

@spaces.GPU
@app.post("/v1/image/segment_batch", response_model=List[ImageSegmentResponse], tags=["Image"])
def image_segment_batch(req: ImageSegmentBatchRequest):
    """
    Batch image segmentation endpoint.
    
    Process multiple images in a single request for better throughput.
    Each image gets its own text prompt.
    """
    try:
        # Load all images
        images = [_load_image(img_ref) for img_ref in req.images]
        
        # Run batch segmentation
        results = image_segment_batch_api(
            images=images,
            texts=req.texts,
            threshold=req.threshold,
            mask_threshold=req.mask_threshold
        )
        
        # Convert results
        responses = []
        for res in results:
            out_masks = _convert_masks(res["masks"], req.output)
            
            boxes = res.get("boxes")
            if boxes is not None and hasattr(boxes, "tolist"):
                boxes = boxes.tolist()
            
            scores = res.get("scores")
            if scores is not None and hasattr(scores, "tolist"):
                scores = scores.tolist()
            
            responses.append({
                "masks": out_masks,
                "boxes": boxes,
                "scores": scores,
                "semantic_mask": None
            })
        
        return responses
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch segmentation failed: {str(e)}")

@spaces.GPU
@app.post("/v1/video/track_text", response_model=VideoTrackResponse, tags=["Video"])
def video_track_text(req: VideoTrackTextRequest):
    """
    Text-based video tracking (PCS - Promptable Class Segmentation).
    
    Track all instances of a concept through video frames using text prompts.
    Uses Sam3VideoModel for high-quality tracking.
    """
    try:
        # Load video frames
        frames = _load_video(req.video)
        
        # Run video tracking
        outputs = video_track_text_api(
            video_frames=frames,
            text=req.text,
            max_frames=req.max_frames
        )
        
        # Convert outputs to response format
        frame_outputs = []
        for frame_idx, frame_data in outputs.items():
            # Extract object IDs, boxes, scores, masks
            object_ids = frame_data.get("object_ids")
            boxes = frame_data.get("boxes")
            scores = frame_data.get("scores")
            masks = frame_data.get("masks")
            
            # Convert to lists if needed
            if boxes is not None and hasattr(boxes, "tolist"):
                boxes = boxes.tolist()
            if scores is not None and hasattr(scores, "tolist"):
                scores = scores.tolist()
            if object_ids is not None and hasattr(object_ids, "tolist"):
                object_ids = object_ids.tolist()
            
            frame_outputs.append({
                "frame_idx": frame_idx,
                "object_ids": object_ids,
                "boxes": boxes,
                "scores": scores,
                "masks": masks
            })
        
        return {"frames": frame_outputs}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video tracking failed: {str(e)}")

@spaces.GPU
@app.post("/v1/video/track_points", response_model=VideoTrackResponse, tags=["Video"])
def video_track_points(req: VideoTrackPointsRequest):
    """
    Point-based video tracking (PVS - Promptable Video Segmentation).
    
    Multi-object tracking with stable IDs across frames using point prompts.
    Uses Sam3TrackerVideoModel for precise object tracking.
    """
    try:
        # Load video frames
        frames = _load_video(req.video)
        
        # Convert objects to API format
        objects = [
            {
                "id": obj.id,
                "points": obj.points,
                "labels": obj.labels
            }
            for obj in req.objects
        ]
        
        # Run video tracking
        results = video_track_points_api(
            video_frames=frames,
            objects=objects,
            max_frames=req.max_frames if req.max_frames > 0 else None
        )
        
        # Convert results to response format
        frame_outputs = []
        for frame_idx, masks in results.items():
            # Convert masks to dict keyed by object ID
            masks_dict = {}
            for obj_id, mask in enumerate(masks, start=1):
                if hasattr(mask, "cpu"):
                    mask = mask.cpu().numpy()
                masks_dict[str(obj_id)] = _mask_to_rle(mask)
            
            frame_outputs.append({
                "frame_idx": frame_idx,
                "masks": masks_dict,
                "object_ids": list(range(1, len(masks) + 1)),
                "boxes": None,
                "scores": None
            })
        
        return {"frames": frame_outputs}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video tracking failed: {str(e)}")

# ============================================================================
# Mount Gradio UI
# ============================================================================

# Mount Gradio at root path
app = gr.mount_gradio_app(app, demo, path="/")

# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=7860,
        reload=False,
        log_level="info"
    )

