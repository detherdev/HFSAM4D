# sam3_client.py
# Python SDK for SAM3 Segmentation Service (FastAPI-compatible)
from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal, Union
import requests
from pydantic import BaseModel, Field
import base64
from pathlib import Path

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
    Python client for SAM3 Segmentation Service (FastAPI-compatible).
    
    Usage:
        # Initialize client
        client = Sam3Client("http://localhost:7860")
        
        # Image segmentation with text
        result = client.image_segment(
            image_url="https://example.com/image.jpg",
            text="cat"
        )
        
        # Image segmentation with points
        result = client.image_segment(
            image_path="/path/to/image.jpg",
            points=[[100, 200], [150, 250]],
            point_labels=[1, 1]
        )
        
        # Batch segmentation
        result = client.image_segment_batch(
            image_urls=["url1.jpg", "url2.jpg"],
            texts=["cat", "dog"]
        )
    """
    
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 120):
        """
        Initialize SAM3 client.
        
        Args:
            base_url: Base URL of the SAM3 service (e.g., "http://localhost:7860")
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()
        if api_key:
            self.s.headers.update({"Authorization": f"Bearer {api_key}"})
    
    @staticmethod
    def _image_to_b64(image_path: str) -> str:
        """Convert local image file to base64."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def health(self) -> Dict[str, Any]:
        """Check service health."""
        r = self.s.get(f"{self.base_url}/v1/health", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def image_segment(
        self,
        image_url: Optional[str] = None,
        image_path: Optional[str] = None,
        text: Optional[str] = None,
        points: Optional[List[List[int]]] = None,
        point_labels: Optional[List[int]] = None,
        boxes: Optional[List[List[int]]] = None,
        box_labels: Optional[List[int]] = None,
        multimask: bool = False,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        return_semantic: bool = False,
        output: OutputMode = "rle"
    ) -> Dict[str, Any]:
        """
        Segment an image using text, points, boxes, or combinations.
        
        Args:
            image_url: URL to image (either this or image_path required)
            image_path: Path to local image file
            text: Text prompt (e.g., "cat", "person")
            points: List of [x, y] coordinates
            point_labels: List of labels (1=foreground, 0=background)
            boxes: List of [x1, y1, x2, y2] boxes
            box_labels: List of box labels
            multimask: Return multiple masks for ambiguous cases
            threshold: Confidence threshold (0.0-1.0)
            mask_threshold: Mask binarization threshold (0.0-1.0)
            return_semantic: Return semantic segmentation mask
            output: Output format ("rle" or "png")
            
        Returns:
            Segmentation result with masks, boxes, and scores
        """
        # Build image reference
        if image_url:
            image_ref = {"url": image_url}
        elif image_path:
            image_ref = {"b64": self._image_to_b64(image_path)}
        else:
            raise ValueError("Either image_url or image_path required")
        
        payload = {
            "image": image_ref,
            "text": text,
            "points": points,
            "point_labels": point_labels,
            "boxes": boxes,
            "box_labels": box_labels,
            "multimask": multimask,
            "threshold": threshold,
            "mask_threshold": mask_threshold,
            "return_semantic": return_semantic,
            "output": output
        }
        
        r = self.s.post(
            f"{self.base_url}/v1/image/segment",
            json=payload,
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def image_segment_batch(
        self,
        image_urls: Optional[List[str]] = None,
        image_paths: Optional[List[str]] = None,
        texts: List[Optional[str]] = None,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        output: OutputMode = "rle"
    ) -> List[Dict[str, Any]]:
        """
        Segment multiple images in batch.
        
        Args:
            image_urls: List of image URLs (either this or image_paths required)
            image_paths: List of local image file paths
            texts: List of text prompts (one per image)
            threshold: Confidence threshold
            mask_threshold: Mask binarization threshold
            output: Output format ("rle" or "png")
            
        Returns:
            List of segmentation results
        """
        # Build image references
        if image_urls:
            images = [{"url": url} for url in image_urls]
        elif image_paths:
            images = [{"b64": self._image_to_b64(path)} for path in image_paths]
        else:
            raise ValueError("Either image_urls or image_paths required")
        
        payload = {
            "images": images,
            "texts": texts,
            "threshold": threshold,
            "mask_threshold": mask_threshold,
            "output": output
        }
        
        r = self.s.post(
            f"{self.base_url}/v1/image/segment_batch",
            json=payload,
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def video_track_text(
        self,
        video_url: Optional[str] = None,
        video_path: Optional[str] = None,
        text: str = "",
        max_frames: int = 50
    ) -> Dict[str, Any]:
        """
        Track objects in video using text prompt.
        
        Args:
            video_url: URL to video (either this or video_path required)
            video_path: Path to local video file
            text: Text prompt describing objects to track
            max_frames: Maximum number of frames to process
            
        Returns:
            Per-frame tracking results with masks, boxes, scores
            
        Example:
            result = client.video_track_text(
                video_url="https://example.com/video.mp4",
                text="person",
                max_frames=100
            )
            print(f"Tracked through {len(result['frames'])} frames")
        """
        # Build video reference
        if video_url:
            video_ref = VideoRef(url=video_url)
        elif video_path:
            video_ref = VideoRef(b64=self._video_to_b64(video_path))
        else:
            raise ValueError("Either video_url or video_path must be provided")
        
        # Build request
        req = VideoTrackTextRequest(
            video=video_ref,
            text=text,
            max_frames=max_frames
        )
        
        r = self.s.post(
            f"{self.base_url}/v1/video/track_text",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def video_track_points(
        self,
        video_url: Optional[str] = None,
        video_path: Optional[str] = None,
        objects: List[Dict[str, Any]] = None,
        max_frames: int = 0
    ) -> Dict[str, Any]:
        """
        Track multiple objects in video using point prompts.
        
        Args:
            video_url: URL to video (either this or video_path required)
            video_path: Path to local video file
            objects: List of objects to track, each with:
                - id: Unique object ID (int, ≥1)
                - points: [[x, y], ...] coordinates
                - labels: [1, 0, ...] (1=foreground, 0=background)
            max_frames: Maximum frames to process (0 = all frames)
            
        Returns:
            Per-frame tracking results for all objects
            
        Example:
            result = client.video_track_points(
                video_url="https://example.com/video.mp4",
                objects=[
                    {"id": 1, "points": [[210, 350]], "labels": [1]},
                    {"id": 2, "points": [[420, 180]], "labels": [1]}
                ],
                max_frames=180
            )
            print(f"Tracked {len(result['frames'])} frames")
        """
        # Build video reference
        if video_url:
            video_ref = VideoRef(url=video_url)
        elif video_path:
            video_ref = VideoRef(b64=self._video_to_b64(video_path))
        else:
            raise ValueError("Either video_url or video_path must be provided")
        
        # Convert objects to Pydantic models
        object_prompts = [VideoObjectPrompt(**obj) for obj in (objects or [])]
        
        # Build request
        req = VideoTrackPointsRequest(
            video=video_ref,
            objects=object_prompts,
            max_frames=max_frames
        )
        
        r = self.s.post(
            f"{self.base_url}/v1/video/track_points",
            json=req.model_dump(exclude_none=True),
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()
    
    @staticmethod
    def _video_to_b64(video_path: str) -> str:
        """Convert local video file to base64."""
        with open(video_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")


# Example usage
if __name__ == "__main__":
    # Initialize client (use http://localhost:7860 for local FastAPI server)
    client = Sam3Client("http://localhost:7860")
    
    # Check health
    health = client.health()
    print(f"Service health: {health}")
    
    # Image segmentation with text
    result = client.image_segment(
        image_url="https://example.com/image.jpg",
        text="cat"
    )
    print(f"Found {len(result['masks'])} masks")
    
    # Image segmentation with points
    result = client.image_segment(
        image_url="https://example.com/image.jpg",
        points=[[100, 200], [150, 250]],
        point_labels=[1, 1]  # Both foreground
    )
    print(f"Segmented with points")
    
    # Batch segmentation
    results = client.image_segment_batch(
        image_urls=["https://example.com/img1.jpg", "https://example.com/img2.jpg"],
        texts=["cat", "dog"]
    )
    print(f"Batch processed {len(results)} images")

