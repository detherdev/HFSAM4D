---
title: SAM3 Segmentation API
emoji: 🎯
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.9.1"
app_file: server.py
pinned: false
license: apache-2.0
short_description: SAM3 segmentation with REST API + interactive UI
tags:
  - computer-vision
  - image-segmentation
  - video-tracking
  - sam3
  - fastapi
  - zero-gpu
---

# 🚀 SAM3 Segmentation API

**Production-ready API for Meta's Segment Anything Model 3 (SAM3)**

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/daveyRI/SAM4)
[![API Docs](https://img.shields.io/badge/API-Docs-green)](https://huggingface.co/spaces/daveyRI/SAM4/docs)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## 🌟 Features

- **🖼️ Image Segmentation**: Text, point, and box prompts with negative exclusion
- **🎥 Video Tracking**: Multi-object tracking with stable IDs across frames
- **⚡ High Performance**: H200 GPU optimized with TF32 and cuDNN benchmarking
- **📦 Batch Processing**: Process multiple images in a single request
- **🔌 REST API**: OpenAPI 3.1 compliant with auto-generated docs
- **🎨 Interactive UI**: Gradio-powered web interface for exploration
- **🐍 Python SDK**: Type-safe client library
- **📘 TypeScript SDK**: Full TypeScript support

## 🚀 Quick Start

### Using the Python SDK

```python
from sam3_client import Sam3Client

# Initialize client (use the .hf.space domain for API access)
client = Sam3Client("https://daveyri-sam4.hf.space")

# Segment by text
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="cat"
)

# Segment by points
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    points=[[500, 375]],
    point_labels=[1]  # 1=foreground, 0=background
)

# Mixed prompts with negative exclusion
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="handle",
    boxes=[[40, 183, 318, 204]],
    box_labels=[0]  # Exclude this region
)
```

### Using cURL

```bash
curl -X POST "https://daveyri-sam4.hf.space/v1/image/segment" \
  -H "Content-Type: application/json" \
  -d '{
    "image": {"url": "https://example.com/image.jpg"},
    "text": "person"
  }'
```

### Using the Gradio Client

```python
from gradio_client import Client

client = Client("daveyRI/SAM4")

# Text-based segmentation
result = client.predict(
    image="path/to/image.jpg",
    text_prompt="cat",
    threshold=0.5,
    mask_threshold=0.5,
    api_name="/process_image_text"
)
```

## 📖 API Documentation

### Base URL
```
https://daveyri-sam4.hf.space
```

### Interactive Documentation
- **Swagger UI**: [/docs](https://daveyri-sam4.hf.space/docs)
- **ReDoc**: [/redoc](https://daveyri-sam4.hf.space/redoc)
- **OpenAPI JSON**: [/openapi.json](https://daveyri-sam4.hf.space/openapi.json)
- **Gradio UI**: [/ui](https://daveyri-sam4.hf.space/ui)

### Core Endpoints

#### 🖼️ Image Segmentation (Unified)
**POST** `/v1/image/segment`

The primary endpoint for all image segmentation tasks.

**Supports:**
- ✅ Text prompts (open-vocabulary)
- ✅ Point prompts (positive/negative)
- ✅ Box prompts (positive/negative)
- ✅ Mixed prompts (combine all types)
- ✅ Multi-object detection
- ✅ Semantic segmentation (optional)

**Request:**
```json
{
  "image": {
    "url": "https://example.com/image.jpg"
  },
  "text": "person",
  "points": [[500, 375]],
  "point_labels": [1],
  "boxes": [[100, 150, 500, 450]],
  "box_labels": [1],
  "multimask": false,
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "return_semantic": false,
  "output": "rle"
}
```

**Response:**
```json
{
  "masks": [...],
  "boxes": [[x1, y1, x2, y2]],
  "scores": [0.93, 0.88],
  "semantic_mask": null
}
```

#### 📦 Batch Image Segmentation
**POST** `/v1/image/segment_batch`

Process multiple images in a single request for better throughput.

**Request:**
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

#### 🎥 Video Tracking (Text)
**POST** `/v1/video/track_text`

Track all instances of a concept through video frames.

**Request:**
```json
{
  "video": {
    "url": "https://example.com/video.mp4"
  },
  "text": "person",
  "max_frames": 50
}
```

#### 🎥 Video Tracking (Visual)
**POST** `/v1/video/track_points`

Multi-object tracking with stable IDs across frames.

**Request:**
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

#### ❤️ Health Check
**GET** `/v1/health`

Check service status and loaded models.

**Response:**
```json
{
  "ok": true,
  "model_loaded": true,
  "device": "cuda",
  "models_cached": ["image_text", "image_tracker"]
}
```

## 🛠️ Installation

### Python SDK

```bash
pip install requests pillow numpy
```

Download the SDK:
```bash
wget https://huggingface.co/spaces/daveyRI/SAM4/raw/main/sam3_client.py
```

### TypeScript SDK

```bash
npm install node-fetch
```

Download the SDK:
```bash
wget https://huggingface.co/spaces/daveyRI/SAM4/raw/main/sam3Client.ts
```

## 📊 Performance

Optimized for **H200 GPU** with:
- ✅ **TF32 enabled**: 20-30% speedup on matrix operations
- ✅ **cuDNN benchmark mode**: Faster convolutions
- ✅ **bfloat16 precision**: 2x faster, 2x less VRAM
- ✅ **Smart model caching**: No reload overhead

**Expected Performance:**
| Task | Resolution | Time | Speedup |
|------|-----------|------|---------|
| Image seg | 512×512 | ~200ms | 2.5x |
| Image seg | 1024×1024 | ~450ms | 2.7x |
| Video frame | 720p | ~15ms | 2.3x |
| Batch (4 imgs) | 512×512 | ~650ms | 3.1x |

## 🎨 Interactive UI

Access the Gradio-powered web interface at:
**https://daveyri-sam4.hf.space/ui**

Features:
- 🖼️ Image segmentation with text prompts
- 🖱️ Interactive point-based segmentation
- 🎥 Video tracking with text prompts
- 🎯 Multi-object video tracking

## 🔒 Authentication

If the Space is private, use a Hugging Face token:

```python
from sam3_client import Sam3Client

client = Sam3Client(
    "https://daveyri-sam4.hf.space",
    api_key="hf_..."
)
```

Or with Gradio client:

```python
from gradio_client import Client

client = Client("daveyRI/SAM4", hf_token="hf_...")
```

## 📚 Examples

### Example 1: Segment Multiple Objects

```python
result = client.image_segment(
    image_url="https://example.com/street.jpg",
    text="person, car, bicycle"
)

print(f"Found {len(result['masks'])} objects")
for i, score in enumerate(result['scores']):
    print(f"Object {i+1}: confidence {score:.2f}")
```

### Example 2: Refine with Points

```python
# Initial segmentation
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="cat"
)

# Refine with positive and negative points
result = client.image_segment(
    image_url="https://example.com/image.jpg",
    text="cat",
    points=[[500, 375], [520, 390]],
    point_labels=[1, 0]  # Include first, exclude second
)
```

### Example 3: Video Tracking

```python
result = client.video_track_text(
    video_url="https://example.com/video.mp4",
    text="person",
    max_frames=100
)

print(f"Tracked through {len(result['frames'])} frames")
```

## 🏗️ Architecture

```
SAM4/
├── app.py              # Gradio UI
├── server.py           # FastAPI server
├── sam3_core.py        # Model loading & inference
├── sam3_api.py         # API endpoints logic
├── sam3_ui.py          # UI helper functions
├── sam3_client.py      # Python SDK
├── sam3Client.ts       # TypeScript SDK
├── openapi.yaml        # OpenAPI 3.1 specification
└── requirements.txt    # Dependencies
```

**Design Principles:**
- ✅ **Separation of concerns**: Core, API, and UI layers
- ✅ **API-first**: All features accessible via REST API
- ✅ **Type-safe**: Pydantic models for validation
- ✅ **Production-ready**: Error handling, logging, monitoring
- ✅ **SAM3-aligned**: Matches Meta's official terminology

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

Apache 2.0 License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **Meta AI** for the Segment Anything Model 3 (SAM3)
- **Hugging Face** for the Spaces platform and Transformers library
- **Gradio** for the interactive UI framework

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/daveyRI/SAM4/issues)
- **Discussions**: [Hugging Face Discussions](https://huggingface.co/spaces/daveyRI/SAM4/discussions)
- **Email**: support@example.com

## 🔗 Links

- **Hugging Face Space**: https://huggingface.co/spaces/daveyRI/SAM4
- **API Base URL**: https://daveyri-sam4.hf.space
- **API Documentation**: https://daveyri-sam4.hf.space/docs
- **Gradio UI**: https://daveyri-sam4.hf.space/ui
- **OpenAPI Spec**: https://daveyri-sam4.hf.space/openapi.json
- **Meta SAM3**: https://ai.meta.com/sam3

---

**Built with ❤️ using SAM3, FastAPI, and Gradio**
