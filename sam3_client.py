# sam3_client.py
# Python SDK for SAM3 Segmentation Service (FastAPI-compatible)

from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal
import requests
import base64
from pathlib import Path

OutputMode = Literal["rle", "png"]


# =============================================================================
# Client
# =============================================================================

class Sam3Client:
    """
    Python client for SAM3 Segmentation Service.

    IMPORTANT:
    - For Hugging Face Spaces, use:
      https://<space-name>.hf.space
    - NOT https://huggingface.co/spaces/...
    """

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout: float = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()

        if api_key:
            self.s.headers.update(
                {"Authorization": f"Bearer {api_key}"}
            )

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _file_to_b64(path: str | Path) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    # -------------------------------------------------------------------------
    # Health
    # -------------------------------------------------------------------------

    def health(self) -> Dict[str, Any]:
        r = self.s.get(
            f"{self.base_url}/v1/health",
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    # -------------------------------------------------------------------------
    # Image APIs
    # -------------------------------------------------------------------------

    def image_segment(
        self,
        *,
        image_url: Optional[str] = None,
        image_path: Optional[str | Path] = None,
        text: Optional[str] = None,
        points: Optional[List[List[int]]] = None,
        point_labels: Optional[List[int]] = None,
        boxes: Optional[List[List[int]]] = None,
        box_labels: Optional[List[int]] = None,
        multimask: bool = False,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        return_semantic: bool = False,
        output: OutputMode = "rle",
    ) -> Dict[str, Any]:
        if image_url:
            image_ref = {"url": image_url}
        elif image_path:
            image_ref = {"b64": self._file_to_b64(image_path)}
        else:
            raise ValueError("Either image_url or image_path is required")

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
            "output": output,
        }

        r = self.s.post(
            f"{self.base_url}/v1/image/segment",
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def image_segment_batch(
        self,
        *,
        image_urls: Optional[List[str]] = None,
        image_paths: Optional[List[str | Path]] = None,
        texts: List[Optional[str]],
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        output: OutputMode = "rle",
    ) -> List[Dict[str, Any]]:

        if image_urls:
            images = [{"url": u} for u in image_urls]
        elif image_paths:
            images = [{"b64": self._file_to_b64(p)} for p in image_paths]
        else:
            raise ValueError("Either image_urls or image_paths is required")

        if len(images) != len(texts):
            raise ValueError("texts length must match images length")

        payload = {
            "images": images,
            "texts": texts,
            "threshold": threshold,
            "mask_threshold": mask_threshold,
            "output": output,
        }

        r = self.s.post(
            f"{self.base_url}/v1/image/segment/batch",
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    # -------------------------------------------------------------------------
    # Video APIs
    # -------------------------------------------------------------------------

    def video_track_text(
        self,
        *,
        video_url: Optional[str] = None,
        video_path: Optional[str | Path] = None,
        text: str,
        max_frames: int = 50,
    ) -> Dict[str, Any]:

        if video_url:
            video_ref = {"url": video_url}
        elif video_path:
            video_ref = {"b64": self._file_to_b64(video_path)}
        else:
            raise ValueError("Either video_url or video_path is required")

        payload = {
            "video": video_ref,
            "text": text,
            "max_frames": max_frames,
        }

        r = self.s.post(
            f"{self.base_url}/v1/video/track_text",
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def video_track_points(
        self,
        *,
        video_url: Optional[str] = None,
        video_path: Optional[str | Path] = None,
        objects: List[Dict[str, Any]],
        max_frames: int = 0,
    ) -> Dict[str, Any]:

        if video_url:
            video_ref = {"url": video_url}
        elif video_path:
            video_ref = {"b64": self._file_to_b64(video_path)}
        else:
            raise ValueError("Either video_url or video_path is required")

        payload = {
            "video": video_ref,
            "objects": objects,
            "max_frames": max_frames,
        }

        r = self.s.post(
            f"{self.base_url}/v1/video/track_points",
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()


# =============================================================================
# Example
# =============================================================================

if __name__ == "__main__":
    client = Sam3Client("http://localhost:7860")

    print("Health:", client.health())

    res = client.image_segment(
        image_url="https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png",
        text="bus",
    )
    print("Masks:", len(res["masks"]))
