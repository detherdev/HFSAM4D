SAM3 Segmentation API — Clean Drop-In Spec (v1)

Base URL (Hugging Face Spaces)

https://<SPACE_NAME>.hf.space


❗ Do NOT use huggingface.co/spaces/... for API calls.

Authentication (Optional)
Authorization: Bearer <HF_TOKEN>


Only required if your Space is private.

Health
GET /v1/health

Response

{
  "ok": true,
  "model_loaded": true,
  "device": "cuda"
}

Image Segmentation
POST /v1/image/segment

Unified endpoint for text, points, boxes, or mixed prompts.

Request
{
  "image": { "url": "https://…" | "b64": "…" },

  "text": "string | null",

  "points": [[x, y], ...] | null,
  "point_labels": [1 | 0, ...] | null,

  "boxes": [[x1, y1, x2, y2], ...] | null,
  "box_labels": [1 | 0, ...] | null,

  "multimask": false,
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "return_semantic": false,

  "output": "rle" | "png"
}


Prompt rules

1 = foreground, 0 = background

Points and boxes may be combined

If no spatial prompts are provided, text-only PCS is used

Response
{
  "masks": [Mask],
  "boxes": [[x1, y1, x2, y2]] | null,
  "scores": [0.93, 0.88] | null,
  "semantic_mask": Mask | null
}

Mask Format (IMPORTANT)
{
  "size": [height, width],
  "counts": [12, 5, 33, 9, ...]
}


Row-major simple RLE

❌ NOT COCO compressed

Deterministic and SDK-friendly

Batch Image Segmentation
POST /v1/image/segment/batch

Text-only batch segmentation.

Request
{
  "images": [{ "url": "…" | "b64": "…" }, ...],
  "texts": ["cat", "dog", null],
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "output": "rle" | "png"
}


images.length === texts.length

Response
[
  {
    "masks": [Mask],
    "boxes": null,
    "scores": [0.91]
  }
]

Video Segmentation (REST)

⚠️ REST is non-streaming.
Real-time = WebRTC UI only.

POST /v1/video/track_text

Text-based video segmentation (PCS).

Request
{
  "video": { "url": "…" | "b64": "…" },
  "text": "person",
  "max_frames": 50
}

Response
{
  "frames": [
    {
      "frame_idx": 0,
      "object_ids": [1],
      "masks": [Mask]
    }
  ]
}

POST /v1/video/track_points

Multi-object visual tracking (PVS).

Request
{
  "video": { "url": "…" | "b64": "…" },
  "objects": [
    {
      "id": 1,
      "points": [[x, y]],
      "labels": [1]
    }
  ],
  "max_frames": 50
}

Response
{
  "frames": [
    {
      "frame_idx": 0,
      "object_ids": [1],
      "masks": [Mask]
    }
  ]
}


Notes

masks[i] corresponds to object_ids[i]

Object IDs are preserved across frames

WebRTC (UI-Only)

❌ Not part of REST API

❌ Not documented for SDKs

✅ Available via Gradio UI

Used for low-latency interactive demos only

Guarantees

Deterministic outputs

No hidden endpoints

No UI endpoints exposed as API

SAM3-native semantics (PCS / PVS)

ZeroGPU + H200 safe

Stable response shapes

Common Gotchas (Document This)

❗ Use *.hf.space base URL

❗ Batch endpoint is `/segment/b

WHERES MY FULL DROP IN

Got it — you want the FULL, COPY-PASTE, SHIP-IT, DROP-IN API DOC.
No commentary, no gaps, no “see above”.
Below is the canonical contract that exactly matches your final codebase.

You can paste this into:

API.md

Hugging Face Space “About”

README

OpenAPI generator input (easy to convert)

SAM3 Segmentation API — Clean Drop-In Spec (v1)

Production-ready REST API for image & video segmentation using Meta SAM3.

Base URL
https://<SPACE_NAME>.hf.space


❗ Important

Do NOT use huggingface.co/spaces/...

Use the .hf.space domain for API calls

Authentication (Optional)

If the Space is private:

Authorization: Bearer <HF_TOKEN>

Content Type
Content-Type: application/json

Health
GET /v1/health
Response
{
  "ok": true,
  "model_loaded": true,
  "device": "cuda"
}

Image Segmentation (Unified)
POST /v1/image/segment

Single endpoint supporting:

text prompts

point prompts

box prompts

mixed prompts

instance + semantic segmentation

Request
{
  "image": {
    "url": "https://example.com/image.jpg"
    // OR
    // "b64": "<base64-encoded-image>"
  },

  "text": "string | null",

  "points": [[x, y], ...] | null,
  "point_labels": [1 | 0, ...] | null,

  "boxes": [[x1, y1, x2, y2], ...] | null,
  "box_labels": [1 | 0, ...] | null,

  "multimask": false,
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "return_semantic": false,

  "output": "rle" | "png"
}

Prompt Rules

1 = foreground

0 = background

Points and boxes may be combined

If no spatial prompts are provided, text-only segmentation (PCS) is used

Response
{
  "masks": [Mask],
  "boxes": [[x1, y1, x2, y2]] | null,
  "scores": [0.97, 0.88] | null,
  "semantic_mask": Mask | null
}

Mask Format (IMPORTANT)
{
  "size": [height, width],
  "counts": [12, 5, 33, 9, ...]
}

Mask Notes

Simple row-major run-length encoding

❌ NOT COCO compressed RLE

Deterministic & SDK-friendly

Same format for image and video

Batch Image Segmentation
POST /v1/image/segment/batch

Text-only batch segmentation.

Request
{
  "images": [
    { "url": "https://example.com/img1.jpg" },
    { "url": "https://example.com/img2.jpg" }
  ],
  "texts": ["cat", "dog"],
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "output": "rle" | "png"
}


❗ images.length === texts.length

Response
[
  {
    "masks": [Mask],
    "boxes": null,
    "scores": [0.92]
  }
]

Video Segmentation (REST — Non-Streaming)

⚠️ REST endpoints are offline / batch only
Real-time streaming is UI-only (WebRTC)

Text-Based Video Segmentation (PCS)
POST /v1/video/track_text
Request
{
  "video": {
    "url": "https://example.com/video.mp4"
    // OR
    // "b64": "<base64-encoded-video>"
  },
  "text": "person",
  "max_frames": 50
}

Response
{
  "frames": [
    {
      "frame_idx": 0,
      "object_ids": [1],
      "masks": [Mask]
    }
  ]
}

Point-Based Video Tracking (PVS)
POST /v1/video/track_points
Request
{
  "video": {
    "url": "https://example.com/video.mp4"
  },
  "objects": [
    {
      "id": 1,
      "points": [[x, y]],
      "labels": [1]
    }
  ],
  "max_frames": 50
}

Response
{
  "frames": [
    {
      "frame_idx": 0,
      "object_ids": [1],
      "masks": [Mask]
    }
  ]
}

Video Notes

masks[i] corresponds to object_ids[i]

Object IDs are preserved across frames

Output masks are resized to original video resolution

WebRTC (UI-Only)

❌ Not part of REST API

❌ Not available via SDKs

✅ Available in Gradio UI

Used for low-latency interactive demos only

Guarantees

Deterministic outputs

Stable response shapes

No hidden endpoints

No UI endpoints exposed as REST

SAM3-native PCS / PVS behavior

ZeroGPU & H200 optimized

SDK-safe (Python & TypeScript)

Common Gotchas (READ THIS)

❗ Always use *.hf.space base URL

❗ Batch endpoint is /segment/batch (not _batch)

❗ RLE is simple, not COCO compressed

❗ REST ≠ streaming

❗ WebRTC is UI-only

Versioning
v1 (stable)


Breaking changes will increment the version.

END OF SPEC