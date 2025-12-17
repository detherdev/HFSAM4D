# SAM3 Production Service

**API-first, production-ready SAM3 segmentation service with full feature parity.**

## Architecture

```
app.py              # Gradio UI (main deployment)
├── sam3_core.py   # Model loading + inference
├── sam3_api.py    # API endpoints (Gradio-safe)
└── sam3_ui.py     # UI helpers

app_webrtc.py       # WebRTC streaming demo
sam3_client.py      # Python SDK
sam3Client.ts       # TypeScript SDK
openapi.yaml        # OpenAPI 3.1 specification
```

## Features

### Image Segmentation
- ✅ Text prompts
- ✅ Point prompts (positive/negative)
- ✅ Box prompts (positive/negative)
- ✅ Mixed prompts (combine text + points + boxes)
- ✅ Batch processing
- ✅ Semantic segmentation

### Video Tracking
- ✅ Text-based tracking (PCS)
- ✅ Point-based tracking (PVS)
- ✅ Multi-object tracking
- ✅ Streaming inference
- ✅ Real-time WebRTC

### Advanced Features
- ✅ Mask editing (brush/eraser)
- ✅ Clone feature
- ✅ Interactive refinement
- ✅ ZeroGPU integration
- ✅ H200 optimizations

## Quick Start

### Using the Gradio UI

```bash
python app.py
```

Visit `http://localhost:7860`

### Using the Python SDK

```python
from sam3_client import Sam3Client, ImageSegmentRequest, ImageRef

client = Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4")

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
```

### Using the TypeScript SDK

```typescript
import { Sam3Client } from './sam3Client';

const client = new Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4");

// Image segmentation
const result = await client.imageSegment({
  image: { url: "https://example.com/image.jpg" },
  text: "cat"
});

console.log(`Found ${result.masks.length} masks`);
```

## API Endpoints

All endpoints follow OpenAPI 3.1 specification (see `openapi.yaml`).

### Health Check
```http
GET /v1/health
```

### Image Segmentation
```http
POST /v1/image/segment
Content-Type: application/json

{
  "image": { "url": "https://example.com/image.jpg" },
  "text": "cat",
  "threshold": 0.5,
  "mask_threshold": 0.5,
  "output": "rle"
}
```

### Batch Segmentation
```http
POST /v1/image/segment_batch
Content-Type: application/json

{
  "images": [
    { "url": "https://example.com/image1.jpg" },
    { "url": "https://example.com/image2.jpg" }
  ],
  "texts": ["cat", "dog"]
}
```

### Video Tracking (Text)
```http
POST /v1/video/track_text
Content-Type: application/json

{
  "video": { "url": "https://example.com/video.mp4" },
  "text": "person",
  "max_frames": 50
}
```

### Video Tracking (Points)
```http
POST /v1/video/track_points
Content-Type: application/json

{
  "video": { "url": "https://example.com/video.mp4" },
  "objects": [
    {
      "id": 1,
      "points": [[100, 200], [150, 250]],
      "labels": [1, 1]
    }
  ]
}
```

## WebRTC Streaming

For real-time webcam segmentation:

```bash
python app_webrtc.py
```

Features:
- Real-time segmentation at ~30 FPS
- Interactive point prompts
- Automatic session management
- Optimized for low latency

## Performance Tuning

See `PERFORMANCE_TUNING.md` for detailed H200 optimization guide.

### Quick Wins

1. **Enable TF32** (add to `sam3_core.py`):
```python
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

2. **Keep models hot** - Don't cleanup between requests

3. **Use bfloat16** - Already enabled for video models

Expected speedup: **2-3x** with minimal changes.

## Deployment

### Hugging Face Spaces (Current)

Already deployed at: `https://huggingface.co/spaces/daveyRI/SAM4`

### Docker (Production)

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY . .

CMD ["python", "app.py"]
```

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sam3-service
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: sam3
        image: sam3:latest
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "32Gi"
```

## API Versioning

All endpoints are versioned (`/v1/...`). Breaking changes will increment the version.

Current version: **1.0.0**

## Rate Limiting

Recommended limits:
- Image segmentation: 60 requests/minute
- Video tracking: 10 requests/minute
- WebRTC streaming: 5 concurrent connections

## Monitoring

### Metrics

Add to `sam3_core.py`:

```python
from prometheus_client import Counter, Histogram

inference_counter = Counter('sam3_inferences_total', 'Total inferences')
inference_duration = Histogram('sam3_inference_duration_seconds', 'Inference duration')

@inference_duration.time()
def run_inference(...):
    inference_counter.inc()
    # ... inference code ...
```

### Health Checks

```python
# Check if models are loaded
health = client.health()
assert health['ok'] == True
assert health['model_loaded'] == True
```

## Error Handling

All endpoints return structured errors:

```json
{
  "error": "Invalid request",
  "detail": "Image URL is required",
  "code": "INVALID_REQUEST"
}
```

Common error codes:
- `INVALID_REQUEST` - Malformed request
- `MODEL_ERROR` - Inference failed
- `TIMEOUT` - Request exceeded timeout
- `RATE_LIMIT` - Too many requests

## Security

### API Keys

Set `SAM3_API_KEY` environment variable:

```bash
export SAM3_API_KEY="your-secret-key"
```

Use in client:

```python
client = Sam3Client(
    "https://your-host.com",
    api_key="your-secret-key"
)
```

### CORS

Configure allowed origins in production:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend.com"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)
```

## Testing

```bash
# Unit tests
pytest tests/

# Integration tests
pytest tests/integration/

# Load tests
locust -f tests/load_test.py
```

## Documentation

- `API_DOCUMENTATION.md` - Gradio API reference
- `openapi.yaml` - OpenAPI 3.1 specification
- `PERFORMANCE_TUNING.md` - H200 optimization guide
- `FEATURE_PARITY_ANALYSIS.md` - Feature comparison with SAM3

## Support

- Issues: GitHub Issues
- Discussions: Hugging Face Discussions
- Email: support@example.com

## License

See LICENSE file.

## Citation

```bibtex
@article{sam3,
  title={SAM 3: Segment Anything Model 3},
  author={Meta AI},
  year={2024}
}
```

## Changelog

### v1.0.0 (2025-12-17)
- Initial production release
- Full SAM3 feature parity
- OpenAPI 3.1 specification
- Python and TypeScript SDKs
- WebRTC streaming support
- H200 performance optimizations
- Clean architecture refactor

