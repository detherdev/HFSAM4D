---
title: SAM3 Segmentation API
emoji: 🎯
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Production SAM3 API with WebRTC streaming (pure Docker)
tags:
  - computer-vision
  - image-segmentation
  - video-tracking
  - sam3
  - fastapi
  - webrtc
  - docker
---

# 🚀 SAM3 Segmentation API (Docker)

**Production-ready Docker deployment of Meta's Segment Anything Model 3 (SAM3)**

Pure FastAPI + WebRTC streaming. No Gradio. No UI conflicts. Just clean, fast APIs.

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/daveyRI/SAMX)
[![API Docs](https://img.shields.io/badge/API-Docs-green)](https://huggingface.co/spaces/daveyRI/SAMX/docs)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## 🌟 Features

- **🖼️ Image Segmentation**: Text, point, and box prompts with negative exclusion
- **🎥 Video Tracking**: Multi-object tracking with stable IDs across frames
- **📡 WebRTC Streaming**: Real-time video segmentation with low latency
- **⚡ High Performance**: A10G GPU optimized with TF32 and cuDNN benchmarking
- **📦 Batch Processing**: Process multiple images in a single request
- **🔌 REST API**: OpenAPI 3.1 compliant with auto-generated docs
- **🐳 Docker Native**: Clean containerized deployment
- **🐍 Python SDK**: Type-safe client library
- **📘 TypeScript SDK**: Full TypeScript support

## 🏗️ Architecture

```
Docker Container (NVIDIA CUDA 12.1)
├── FastAPI (pure, no Gradio)
├── SAM3 Models (facebook/sam3)
├── WebRTC Server (aiortc)
└── Uvicorn (ASGI server)
```

**What we eliminated:**
- ❌ Gradio schema introspection bugs
- ❌ `/gradio_api/info` crashes
- ❌ UI routing conflicts
- ❌ Implicit queue/GPU magic
- ❌ Pydantic compatibility landmines

**What we gained:**
- ✅ Pure FastAPI control
- ✅ Full OpenAPI compliance
- ✅ Predictable GPU lifecycle
- ✅ Production parity (AWS/GCP compatible)
- ✅ Real-time streaming support
- ✅ Faster cold starts
- ✅ Smaller container size

## 🚀 Quick Start

### Using the Python SDK

```python
from sam3_client import Sam3Client

# Initialize client
client = Sam3Client("https://daveyri-samx.hf.space")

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
curl -X POST "https://daveyri-samx.hf.space/v1/image/segment" \
  -H "Content-Type: application/json" \
  -d '{
    "image": {"url": "https://example.com/image.jpg"},
    "text": "person"
  }'
```

## 📖 API Documentation

### Base URL
```
https://daveyri-samx.hf.space
```

### Interactive Documentation
- **Swagger UI**: [/docs](https://daveyri-samx.hf.space/docs)
- **ReDoc**: [/redoc](https://daveyri-samx.hf.space/redoc)
- **OpenAPI JSON**: [/openapi.json](https://daveyri-samx.hf.space/openapi.json)

### Core Endpoints

#### 🖼️ Image Segmentation
**POST** `/v1/image/segment`

Unified endpoint for all image segmentation tasks.

**Request:**
```json
{
  "image": {"url": "https://example.com/image.jpg"},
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

#### 📦 Batch Segmentation
**POST** `/v1/image/segment/batch`

Process multiple images in a single request.

#### 🎥 Video Tracking (Text)
**POST** `/v1/video/track_text`

Track objects by text description through video frames.

#### 🎥 Video Tracking (Points)
**POST** `/v1/video/track_points`

Multi-object tracking with visual prompts.

#### 📡 WebRTC Streaming (NEW)
**POST** `/v1/stream/webrtc/offer`

Real-time video segmentation via WebRTC.

**Request:**
```json
{
  "sdp": "...",
  "type": "offer",
  "text_prompt": "person",
  "threshold": 0.5,
  "mask_threshold": 0.5
}
```

**Response:**
```json
{
  "sdp": "...",
  "type": "answer",
  "session_id": "uuid"
}
```

#### ❤️ Health Check
**GET** `/health`

Container health probe with GPU metrics.

**Response:**
```json
{
  "ok": true,
  "model_loaded": true,
  "device": "cuda",
  "models_cached": ["image_text"],
  "gpu_available": true,
  "gpu_memory_allocated": 2.34,
  "gpu_memory_reserved": 3.12
}
```

#### ✅ Readiness Probe
**GET** `/ready`

Kubernetes-style readiness check.

## 🐳 Docker Deployment

### Local Build & Run

```bash
# Clone the repository
git clone https://huggingface.co/spaces/daveyRI/SAMX
cd SAMX

# Build Docker image
docker build -t sam3-api .

# Run container (requires NVIDIA GPU)
docker run --gpus all -p 7860:7860 sam3-api
```

### Docker Compose

```yaml
version: '3.8'
services:
  sam3-api:
    build: .
    ports:
      - "7860:7860"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Hugging Face Spaces

1. Create a new Space with SDK: Docker
2. Push your code:
```bash
git clone https://huggingface.co/spaces/daveyRI/SAMX
cd SAMX
# Copy all files from this repo
git add .
git commit -m "Initial Docker deployment"
git push
```

3. HF will automatically:
   - Build the Docker container
   - Attach GPU (A10G recommended)
   - Route traffic to port 7860
   - Provide HTTPS endpoint

## 📊 Performance

Optimized for **A10G GPU** (24GB VRAM):
- ✅ **TF32 enabled**: 20-30% speedup on matrix operations
- ✅ **cuDNN benchmark mode**: Faster convolutions
- ✅ **bfloat16 precision**: 2x faster, 2x less VRAM
- ✅ **Smart model caching**: No reload overhead

**Expected Performance:**
| Task | Resolution | Time | Throughput |
|------|-----------|------|------------|
| Image seg | 512×512 | ~200ms | 5 fps |
| Image seg | 1024×1024 | ~450ms | 2.2 fps |
| Video frame | 720p | ~15ms | 66 fps |
| Batch (4 imgs) | 512×512 | ~650ms | 6.1 img/s |
| WebRTC stream | 720p | ~50ms | 20 fps |

## 📡 WebRTC Streaming

Real-time video segmentation with WebRTC:

```javascript
// Client-side example (JavaScript)
const pc = new RTCPeerConnection();

// Add local video stream
const stream = await navigator.mediaDevices.getUserMedia({ video: true });
stream.getTracks().forEach(track => pc.addTrack(track, stream));

// Create offer
const offer = await pc.createOffer();
await pc.setLocalDescription(offer);

// Send to server
const response = await fetch('/v1/stream/webrtc/offer', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    sdp: offer.sdp,
    type: offer.type,
    text_prompt: 'person'
  })
});

const { sdp, type } = await response.json();
await pc.setRemoteDescription({ sdp, type });

// Receive processed video
pc.ontrack = (event) => {
  document.getElementById('video').srcObject = event.streams[0];
};
```

## 🛠️ Development

### Project Structure

```
SAMX/
├── Dockerfile              # Container definition
├── .dockerignore          # Build optimization
├── requirements.txt       # Python dependencies
├── server.py              # FastAPI application
├── sam3_core.py          # Model loading & GPU management
├── sam3_api.py           # Segmentation logic
├── sam3_stream.py        # WebRTC endpoints
├── sam3_client.py        # Python SDK
├── sam3Client.ts         # TypeScript SDK
└── openapi.yaml          # API specification
```

### Environment Variables

```bash
# Optional configuration
CUDA_VISIBLE_DEVICES=0     # GPU selection
OMP_NUM_THREADS=1          # OpenMP threads
TORCH_HOME=/app/.cache     # Model cache location
```

## 🔒 Authentication

For private Spaces, use Hugging Face tokens:

```python
from sam3_client import Sam3Client

client = Sam3Client(
    "https://daveyri-samx.hf.space",
    api_key="hf_..."
)
```

## 📚 Examples

### Example 1: Segment Multiple Objects

```python
result = client.image_segment(
    image_url="https://example.com/street.jpg",
    text="person, car, bicycle"
)

print(f"Found {len(result['masks'])} objects")
```

### Example 2: Video Tracking

```python
result = client.video_track_text(
    video_url="https://example.com/video.mp4",
    text="person",
    max_frames=100
)

print(f"Tracked through {len(result['frames'])} frames")
```

### Example 3: WebRTC Real-time

See `/examples/webrtc_client.html` for a complete browser-based example.

## 🤝 Contributing

Contributions welcome! This is a clean, production-grade implementation.

## 📄 License

Apache 2.0 License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **Meta AI** for Segment Anything Model 3 (SAM3)
- **Hugging Face** for Spaces platform and Transformers library
- **aiortc** for WebRTC implementation

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/daveyRI/SAMX/issues)
- **Discussions**: [Hugging Face Discussions](https://huggingface.co/spaces/daveyRI/SAMX/discussions)

## 🔗 Links

- **Hugging Face Space**: https://huggingface.co/spaces/daveyRI/SAMX
- **API Base URL**: https://daveyri-samx.hf.space
- **API Documentation**: https://daveyri-samx.hf.space/docs
- **OpenAPI Spec**: https://daveyri-samx.hf.space/openapi.json
- **Meta SAM3**: https://ai.meta.com/sam3

---

**Built with ❤️ using SAM3, FastAPI, Docker, and WebRTC**

*No Gradio. No bugs. Just production.*
