# sam3_client.py
# Python SDK for SAM3 Segmentation Service
from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal, Union
import requests
from pydantic import BaseModel, Field

OutputMode = Literal["rle", "png"]

class ImageRef(BaseModel):
    """Image reference - either URL or base64."""
    url: Optional[str] = None
    b64: Optional[str] = Field(None, description="Base64-encoded image bytes (no data: prefix)")

class VideoRef(BaseModel):
    """Video reference - either URL or base64."""
    url: Optional[str] = None
    b64: Optional[str] = Field(None, description="Base64-encoded video bytes (no data: prefix)")

class ImageSegmentRequest(BaseModel):
    """Request for unified image segmentation."""
    image: ImageRef
    text: Optional[str] = None
    points: Optional[List[List[int]]] = Field(None, description="[[x, y], ...] pixel coordinates")
    point_labels: Optional[List[int]] = Field(None, description="1=positive, 0=negative")
    boxes: Optional[List[List[int]]] = Field(None, description="[[x1, y1, x2, y2], ...] XYXY boxes")
    box_labels: Optional[List[int]] = Field(None, description="1=positive include, 0=negative exclude")
    multimask: bool = False
    threshold: float = 0.5
    mask_threshold: float = 0.5
    return_semantic: bool = False
    output: OutputMode = "rle"

class ImageSegmentBatchRequest(BaseModel):
    """Request for batch image segmentation."""
    images: List[ImageRef] = Field(..., min_length=1)
    texts: List[Optional[str]] = Field(..., min_length=1)
    threshold: float = 0.5
    mask_threshold: float = 0.5
    output: OutputMode = "rle"

class VideoObjectPrompt(BaseModel):
    """Object prompt for video tracking."""
    id: int = Field(..., ge=1, description="Object ID")
    points: List[List[int]] = Field(..., min_length=1, description="[[x, y], ...] pixel coordinates")
    labels: List[int] = Field(..., min_length=1, description="1=positive, 0=negative")

class VideoTrackTextRequest(BaseModel):
    """Request for text-based video tracking."""
    video: VideoRef
    text: str
    max_frames: int = 50
    streaming: bool = False

class VideoTrackPointsRequest(BaseModel):
    """Request for point-based video tracking."""
    video: VideoRef
    objects: List[VideoObjectPrompt] = Field(..., min_length=1)
    max_frames: int = Field(0, description="0 = all frames")
    streaming: bool = False

class Sam3Client:
    """
    Python client for SAM3 Segmentation Service.
    
    Usage:
        client = Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4")
        
        # Image segmentation
        req = ImageSegmentRequest(
            image=ImageRef(url="https://example.com/image.jpg"),
            text="cat"
        )
        result = client.image_segment(req)
        
        # Video tracking
        req = VideoTrackTextRequest(
            video=VideoRef(url="https://example.com/video.mp4"),
            text="person"
        )
        result = client.video_track_text(req)
    """
    
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 120):
        """
        Initialize SAM3 client.
        
        Args:
            base_url: Base URL of the SAM3 service
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()
        if api_key:
            self.s.headers.update({"Authorization": f"Bearer {api_key}"})

    def health(self) -> Dict[str, Any]:
        """Check service health."""
        r = self.s.get(f"{self.base_url}/v1/health", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def image_segment(self, req: ImageSegmentRequest) -> Dict[str, Any]:
        """
        Segment an image using text, points, boxes, or combinations.
        
        Args:
            req: Image segmentation request
            
        Returns:
            Segmentation result with masks, boxes, and scores
        """
        r = self.s.post(
            f"{self.base_url}/v1/image/segment",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def image_segment_batch(self, req: ImageSegmentBatchRequest) -> List[Dict[str, Any]]:
        """
        Segment multiple images in batch.
        
        Args:
            req: Batch segmentation request
            
        Returns:
            List of segmentation results
        """
        r = self.s.post(
            f"{self.base_url}/v1/image/segment_batch",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def video_track_text(self, req: VideoTrackTextRequest) -> Dict[str, Any]:
        """
        Track objects in video using text prompt.
        
        Args:
            req: Video text tracking request
            
        Returns:
            Per-frame tracking results
        """
        r = self.s.post(
            f"{self.base_url}/v1/video/track_text",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def video_track_points(self, req: VideoTrackPointsRequest) -> Dict[str, Any]:
        """
        Track multiple objects in video using point prompts.
        
        Args:
            req: Video point tracking request
            
        Returns:
            Per-frame tracking results for all objects
        """
        r = self.s.post(
            f"{self.base_url}/v1/video/track_points",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()


# Example usage
if __name__ == "__main__":
    client = Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4")
    
    # Check health
    health = client.health()
    print(f"Service health: {health}")
    
    # Image segmentation with text
    req = ImageSegmentRequest(
        image=ImageRef(url="https://example.com/image.jpg"),
        text="cat"
    )
    result = client.image_segment(req)
    print(f"Found {len(result['masks'])} masks")
    
    # Image segmentation with points
    req = ImageSegmentRequest(
        image=ImageRef(url="https://example.com/image.jpg"),
        points=[[100, 200], [150, 250]],
        point_labels=[1, 1]  # Both foreground
    )
    result = client.image_segment(req)
    print(f"Segmented with {len(req.points)} points")

