# 🚀 SAM3 Segmentation API — Complete Specification (v1)

## Base URL

```
https://huggingface.co/spaces/daveyRI/SAM4
```

## API Version

**v1**

---

## 🔹 Overview

This API provides **promptable segmentation and tracking** using Meta's **SAM3 model**.

### Supported Prompt Types

- ✅ **Text prompts** (open-vocabulary)
- ✅ **Point prompts** (positive / negative)
- ✅ **Box prompts** (positive / negative)
- ✅ **Combined prompts** (mix all types)
- ✅ **Image & video inputs**

### Supported Outputs

- ✅ **Instance masks** (RLE or PNG)
- ✅ **Bounding boxes**
- ✅ **Confidence scores**
- ✅ **(Optional) semantic segmentation**
- ✅ **Video object tracking**

---

## 🔹 Authentication

If the Space is **private**, use a Hugging Face token:

```python
from sam3_client import Sam3Client

client = Sam3Client(
    "https://huggingface.co/spaces/daveyRI/SAM4",
    api_key="hf_..."
)
```

---

## 📸 IMAGE ENDPOINTS

### 1️⃣ Image Segmentation — Unified Prompt API (⭐ Recommended)

**POST** `/v1/image/segment`

This is the **primary endpoint** for all image segmentation tasks.

#### Request

```json
{
  "image": {
    "url": "https://example.com/image.jpg"
  },
  "text": "handle",
  "points": [[210, 350]],
  "point_labels": [1],
  "boxes": [[40, 183, 318, 204]],
  "box_labels": [0],
  "multimask": false,
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "return_semantic": false,
  "output": "rle"
}
```

#### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `image` | `ImageRef` | ✅ Yes | - | Image URL or base64 |
| `text` | `string` | ❌ No | `null` | Text prompt (e.g., "cat", "person") |
| `points` | `[[x, y], ...]` | ❌ No | `null` | Point coordinates |
| `point_labels` | `[1, 0, ...]` | ❌ No | `null` | 1=foreground, 0=background |
| `boxes` | `[[x1,y1,x2,y2], ...]` | ❌ No | `null` | Bounding boxes (XYXY format) |
| `box_labels` | `[1, 0, ...]` | ❌ No | `null` | 1=include, 0=exclude |
| `multimask` | `boolean` | ❌ No | `false` | Return multiple masks for ambiguity |
| `threshold` | `float` | ❌ No | `0.5` | Confidence threshold (0.0-1.0) |
| `mask_threshold` | `float` | ❌ No | `0.5` | Mask binarization threshold (0.0-1.0) |
| `return_semantic` | `boolean` | ❌ No | `false` | Return semantic segmentation mask |
| `output` | `"rle"` or `"png"` | ❌ No | `"rle"` | Output format |

#### Response

```json
{
  "masks": [...],
  "boxes": [[x1, y1, x2, y2]],
  "scores": [0.93, 0.88],
  "semantic_mask": null
}
```

#### Notes

- ✅ **Text + visual prompts combined**
- ✅ **Supports negative exclusion**
- ✅ **Matches SAM3 design exactly**
- ✅ **Uses `Sam3Model` for text, `Sam3TrackerModel` for points/boxes**

#### Python Example

```python
from sam3_client import Sam3Client

client = Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4")

result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="cat",
    points=[[500, 375]],
    point_labels=[1]
)

print(f"Found {len(result['masks'])} masks")
```

#### cURL Example

```bash
curl -X POST "https://huggingface.co/spaces/daveyRI/SAM4/v1/image/segment" \
  -H "Content-Type: application/json" \
  -d '{
    "image": {"url": "https://example.com/image.jpg"},
    "text": "person",
    "threshold": 0.5
  }'
```

---

### 2️⃣ Batch Image Segmentation

**POST** `/v1/image/segment_batch`

Process **multiple images** in a single request for better throughput.

#### Request

```json
{
  "images": [
    {"url": "https://example.com/img1.jpg"},
    {"url": "https://example.com/img2.jpg"}
  ],
  "texts": ["person", "car"],
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "output": "rle"
}
```

#### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `images` | `[ImageRef, ...]` | ✅ Yes | - | List of images |
| `texts` | `[string, ...]` | ✅ Yes | - | Text prompts (one per image) |
| `threshold` | `float` | ❌ No | `0.5` | Confidence threshold |
| `mask_threshold` | `float` | ❌ No | `0.5` | Mask threshold |
| `output` | `"rle"` or `"png"` | ❌ No | `"rle"` | Output format |

#### Response

```json
[
  {
    "masks": [...],
    "boxes": [[x1, y1, x2, y2]],
    "scores": [0.93]
  },
  {
    "masks": [...],
    "boxes": [[x1, y1, x2, y2]],
    "scores": [0.88]
  }
]
```

#### Notes

- ✅ **High-throughput**
- ✅ **Single forward pass**
- ✅ **Best for backend workloads**

#### Python Example

```python
result = client.image_segment_batch(
    images=[
        {"url": "https://example.com/img1.jpg"},
        {"url": "https://example.com/img2.jpg"}
    ],
    texts=["person", "car"]
)

for i, res in enumerate(result):
    print(f"Image {i+1}: {len(res['masks'])} objects")
```

---

## 🎥 VIDEO ENDPOINTS

### 3️⃣ Video Segmentation — Text Prompt (PCS)

**POST** `/v1/video/track_text`

Track **all instances** of a concept through video frames using text prompts.

#### Request

```json
{
  "video": {
    "url": "https://example.com/video.mp4"
  },
  "text": "person",
  "max_frames": 50
}
```

#### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `video` | `VideoRef` | ✅ Yes | - | Video URL or base64 |
| `text` | `string` | ✅ Yes | - | Text prompt |
| `max_frames` | `integer` | ❌ No | `50` | Maximum frames to process |

#### Response

```json
{
  "frames": [
    {
      "frame_idx": 0,
      "object_ids": [1, 2],
      "boxes": [[x1, y1, x2, y2], ...],
      "masks": [...]
    },
    {
      "frame_idx": 1,
      "object_ids": [1, 2],
      "boxes": [[x1, y1, x2, y2], ...],
      "masks": [...]
    }
  ]
}
```

#### Notes

- ✅ **Uses `Sam3VideoModel`**
- ✅ **Tracks all instances automatically**
- ✅ **Best quality when video is preloaded**

#### Python Example

```python
result = client.video_track_text(
    video_url="https://example.com/video.mp4",
    text="person",
    max_frames=100
)

print(f"Tracked through {len(result['frames'])} frames")
```

---

### 4️⃣ Video Tracking — Visual Prompts (PVS)

**POST** `/v1/video/track_points`

**Multi-object tracking** with stable IDs across frames using point prompts.

#### Request

```json
{
  "video": {
    "url": "https://example.com/video.mp4"
  },
  "objects": [
    {
      "id": 1,
      "points": [[210, 350]],
      "labels": [1]
    },
    {
      "id": 2,
      "points": [[420, 180]],
      "labels": [1]
    }
  ],
  "max_frames": 180
}
```

#### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `video` | `VideoRef` | ✅ Yes | - | Video URL or base64 |
| `objects` | `[VideoObjectPrompt, ...]` | ✅ Yes | - | Objects to track |
| `max_frames` | `integer` | ❌ No | `0` | Max frames (0 = all frames) |

**VideoObjectPrompt:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | `integer` | ✅ Yes | Unique object ID (≥1) |
| `points` | `[[x, y], ...]` | ✅ Yes | Point coordinates |
| `labels` | `[1, 0, ...]` | ✅ Yes | 1=foreground, 0=background |

#### Response

```json
{
  "frames": [
    {
      "frame_idx": 0,
      "masks": {
        "1": "...",
        "2": "..."
      }
    },
    {
      "frame_idx": 1,
      "masks": {
        "1": "...",
        "2": "..."
      }
    }
  ]
}
```

#### Notes

- ✅ **Uses `Sam3TrackerVideoModel`**
- ✅ **Multi-object tracking**
- ✅ **Stable object IDs across frames**

#### Python Example

```python
result = client.video_track_points(
    video_url="https://example.com/video.mp4",
    objects=[
        {"id": 1, "points": [[210, 350]], "labels": [1]},
        {"id": 2, "points": [[420, 180]], "labels": [1]}
    ],
    max_frames=180
)

print(f"Tracked {len(result['frames'])} frames")
```

---

## ❤️ HEALTH CHECK

### Health Check

**GET** `/v1/health`

Check service status and loaded models.

#### Response

```json
{
  "ok": true,
  "model_loaded": true,
  "device": "cuda",
  "models_cached": ["image_text", "image_tracker"]
}
```

#### Python Example

```python
health = client.health()
print(f"Service OK: {health['ok']}")
print(f"Models loaded: {health['models_cached']}")
```

---

## 📡 STREAMING (EXPERIMENTAL)

### Real-Time Streaming (WebRTC)

Implemented via **Gradio WebRTC / FastRTC**.

#### Characteristics

- ✅ **Frame-by-frame inference**
- ✅ **Low latency**
- ⚠️ **Reduced quality vs preloaded video**
- ⚠️ **No future-frame heuristics**

#### Best Practices

1. **Segment every K frames** (e.g., every 5-10 frames)
2. **Propagate masks between frames**
3. **Use fixed input resolution**

---

## ❌ EXCLUDED ENDPOINTS (UI-ONLY)

These endpoints are **hidden from the API** and exist only for browser interactions:

- ❌ `/process_image_tracker_wrapper`
- ❌ `/on_video_upload`
- ❌ `/add_point_video_preview`
- ❌ `/reset_tracking_view`
- ❌ `/lambda`, `/lambda_*`

**Do not use these endpoints programmatically.** They are marked with `api_name=False` in Gradio.

---

## 🧠 Design Guarantees

✅ **No SelectData in APIs** — All APIs use explicit structured inputs  
✅ **Explicit structured inputs** — Pydantic models for validation  
✅ **Deterministic behavior** — Same input → same output  
✅ **SDK-friendly** — Type-safe clients for Python and TypeScript  
✅ **SAM3-aligned terminology** — Matches Meta's official naming  
✅ **Backward-compatible versioning** — `/v1/` prefix for future versions  

---

## 🏁 Recommended Endpoints

For **95% of use cases**, use these two endpoints:

1. **`POST /v1/image/segment`** — Unified image segmentation
2. **`POST /v1/video/track_points`** — Multi-object video tracking

These expose the full power of SAM3 with clean, composable APIs.

---

## 📚 Common Patterns

### Pattern 1: Text-Only Segmentation

```python
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="cat"
)
```

### Pattern 2: Point-Based Refinement

```python
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    points=[[500, 375], [520, 390]],
    point_labels=[1, 0]  # Include first, exclude second
)
```

### Pattern 3: Box-Based Exclusion

```python
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="person",
    boxes=[[100, 100, 200, 200]],
    box_labels=[0]  # Exclude this region
)
```

### Pattern 4: Mixed Prompts

```python
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="handle",
    points=[[210, 350]],
    point_labels=[1],
    boxes=[[40, 183, 318, 204]],
    box_labels=[0]
)
```

### Pattern 5: Batch Processing

```python
results = client.image_segment_batch(
    images=[
        {"url": "https://example.com/img1.jpg"},
        {"url": "https://example.com/img2.jpg"},
        {"url": "https://example.com/img3.jpg"}
    ],
    texts=["person", "car", "bicycle"]
)
```

---

## 🔗 Additional Resources

- **OpenAPI Specification**: `/openapi.json`
- **Swagger UI**: `/docs`
- **ReDoc**: `/redoc`
- **Python SDK**: `sam3_client.py`
- **TypeScript SDK**: `sam3Client.ts`

---

## 📞 Support

- **GitHub Issues**: [Report bugs](https://github.com/daveyRI/SAM4/issues)
- **Hugging Face Discussions**: [Ask questions](https://huggingface.co/spaces/daveyRI/SAM4/discussions)
- **Email**: support@example.com

---

**Built with ❤️ using SAM3, FastAPI, and Gradio**
