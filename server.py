# server.py
# FastAPI server with OpenAPI + mounted Gradio UI (FIXED)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Union, Dict, Any
import base64, io, requests, os, tempfile
from PIL import Image
import numpy as np
import torch
import spaces
import cv2
import gradio as gr

# Import Gradio demo
from app import demo

# Import API functions
from sam3_api import (
    image_segment_api,
    image_segment_batch_api,
    video_track_text_api,
    video_track_points_api,
)
from sam3_core import MODELS, device

# ============================================================================
# H200 Performance Optimizations
# ============================================================================

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print("🚀 H200 Performance optimizations enabled (TF32 + cuDNN benchmark)")

# ============================================================================
# Pydantic Models
# ============================================================================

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

class VideoObjectPrompt(BaseModel):
    id: int
    points: List[List[int]]
    labels: List[int]

class VideoTrackTextRequest(BaseModel):
    video: VideoRef
    text: str
    max_frames: int = 50

class VideoTrackPointsRequest(BaseModel):
    video: VideoRef
    objects: List[VideoObjectPrompt]
    max_frames: int = 0

class VideoFrameOutput(BaseModel):
    frame_idx: int
    object_ids: Optional[List[int]] = None
    boxes: Optional[List[List[int]]] = None
    scores: Optional[List[float]] = None
    masks: Optional[Dict[str, Any]] = None

class VideoTrackResponse(BaseModel):
    frames: List[VideoFrameOutput]

# ============================================================================
# Helpers
# ============================================================================

def _load_image(ref: ImageRef) -> Image.Image:
    if ref.url:
        r = requests.get(ref.url, timeout=30)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    if ref.b64:
        return Image.open(io.BytesIO(base64.b64decode(ref.b64))).convert("RGB")
    raise ValueError("image.url or image.b64 required")

def _load_video(ref: VideoRef) -> List[np.ndarray]:
    if ref.url:
        r = requests.get(ref.url, timeout=60)
        r.raise_for_status()
        video_bytes = r.content
    elif ref.b64:
        video_bytes = base64.b64decode(ref.b64)
    else:
        raise ValueError("video.url or video.b64 required")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        path = f.name

    cap = cv2.VideoCapture(path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    os.unlink(path)
    return frames

def _mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    m = (mask > 0).astype(np.uint8)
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

def _mask_to_png_b64(mask: np.ndarray) -> str:
    img = Image.fromarray((mask.astype(np.uint8) * 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def _convert_masks(masks, mode):
    out = []
    for m in masks:
        arr = m.cpu().numpy() if hasattr(m, "cpu") else np.array(m)
        arr = arr.squeeze()
        out.append(_mask_to_rle(arr) if mode == "rle" else _mask_to_png_b64(arr))
    return out

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="SAM3 Segmentation Service",
    version="1.0.0",
    docs_url="/docs",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/v1/health", response_model=HealthResponse)
def health():
    return {
        "ok": True,
        "model_loaded": len(MODELS) > 0,
        "device": device,
        "models_cached": list(MODELS.keys()),
    }

@spaces.GPU
@app.post("/v1/image/segment", response_model=ImageSegmentResponse)
def image_segment(req: ImageSegmentRequest):
    image = _load_image(req.image)
    res = image_segment_api(**req.model_dump(exclude={"image", "output"}), image=image)
    return {
        "masks": _convert_masks(res["masks"], req.output),
        "boxes": res.get("boxes"),
        "scores": res.get("scores"),
        "semantic_mask": None,
    }

@spaces.GPU
@app.post("/v1/image/segment/batch", response_model=List[ImageSegmentResponse])
def image_segment_batch(req: ImageSegmentBatchRequest):
    images = [_load_image(i) for i in req.images]
    results = image_segment_batch_api(images, req.texts, req.threshold, req.mask_threshold)
    return [
        {
            "masks": _convert_masks(r["masks"], req.output),
            "boxes": r.get("boxes"),
            "scores": r.get("scores"),
            "semantic_mask": None,
        }
        for r in results
    ]

@spaces.GPU
@app.post("/v1/video/track_text", response_model=VideoTrackResponse)
def video_track_text(req: VideoTrackTextRequest):
    frames = _load_video(req.video)
    outputs = video_track_text_api(frames, req.text, req.max_frames)
    return {"frames": [{"frame_idx": k, **v} for k, v in outputs.items()]}

@spaces.GPU
@app.post("/v1/video/track_points", response_model=VideoTrackResponse)
def video_track_points(req: VideoTrackPointsRequest):
    frames = _load_video(req.video)
    results = video_track_points_api(frames, [o.model_dump() for o in req.objects], req.max_frames)
    frames_out = []
    for idx, masks in results.items():
        frames_out.append({
            "frame_idx": idx,
            "object_ids": list(range(1, len(masks) + 1)),
            "masks": {str(i+1): _mask_to_rle(m) for i, m in enumerate(masks)},
        })
    return {"frames": frames_out}

# ============================================================================
# Mount Gradio UI (FIXED)
# ============================================================================

# ✅ IMPORTANT: mount Gradio at /ui, NOT /
app = gr.mount_gradio_app(app, demo, path="/ui")

# ============================================================================
# Run
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=7860)
