# 🐳 Docker Deployment Guide

Complete guide for deploying SAM3 API on Hugging Face Spaces with Docker.

## 📋 Prerequisites

- Git
- Docker (for local testing)
- NVIDIA GPU with Docker support (for local testing)
- Hugging Face account

## 🚀 Quick Deployment to Hugging Face

### Step 1: Clone Your Space

```bash
git clone https://huggingface.co/spaces/daveyRI/SAMX
cd SAMX
```

### Step 2: Copy Docker Files

Copy these files from your HFSAM4D directory to SAMX:

```bash
# Core files
cp Dockerfile .dockerignore README.md requirements.txt SAMX/

# Python modules
cp server.py sam3_core.py sam3_api.py sam3_stream.py SAMX/

# SDKs (optional)
cp sam3_client.py sam3Client.ts openapi.yaml SAMX/
```

### Step 3: Push to Hugging Face

```bash
cd SAMX
git add .
git commit -m "Docker deployment: Pure FastAPI + WebRTC"
git push
```

### Step 4: Configure Space

Go to your Space settings on Hugging Face:

1. **Hardware**: Select GPU (A10G recommended)
2. **SDK**: Should auto-detect as Docker
3. **Port**: Should auto-detect as 7860

### Step 5: Wait for Build

Hugging Face will:
- Build your Docker image (~5-10 minutes)
- Attach GPU
- Start the container
- Provide HTTPS endpoint

## 🧪 Local Testing

### Test with Docker Script

```bash
cd HFSAM4D
./test_docker.sh
```

This will:
- Build the Docker image
- Start the container
- Run health checks
- Test API endpoints
- Optionally run a segmentation test

### Manual Docker Commands

```bash
# Build image
docker build -t sam3-api .

# Run container
docker run -d \
  --name sam3-api \
  --gpus all \
  -p 7860:7860 \
  sam3-api

# View logs
docker logs -f sam3-api

# Test health
curl http://localhost:7860/health

# Stop container
docker stop sam3-api

# Remove container
docker rm sam3-api
```

## 📊 Monitoring

### Health Checks

```bash
# Basic health
curl https://daveyri-samx.hf.space/health

# Readiness probe
curl https://daveyri-samx.hf.space/ready

# WebRTC stats
curl https://daveyri-samx.hf.space/v1/stream/stats
```

### View Logs on HF

1. Go to your Space page
2. Click "Logs" tab
3. Monitor startup and requests

### GPU Memory

Check GPU usage in logs:

```
🚀 SAM3 Core initialized
🖥️  Device: cuda
🎮 GPU: NVIDIA A10G
💾 VRAM: 22.20 GB
⚡ TF32 + cuDNN benchmark enabled
```

## 🔧 Troubleshooting

### Container Won't Start

**Check logs:**
```bash
docker logs sam3-api
```

**Common issues:**
- Missing GPU support: Install nvidia-docker
- Port conflict: Change port mapping
- Out of memory: Reduce batch size or use smaller model

### API Returns 500 Errors

**Check:**
1. Model download completed (first request is slow)
2. GPU memory available
3. Input image format (must be RGB)
4. Request payload size (max 10MB recommended)

### Slow First Request

**Expected behavior:**
- First request downloads models (~2-5GB)
- Subsequent requests use cached models
- Warmup: ~30-60 seconds

**Speed up:**
Pre-cache models in Dockerfile:

```dockerfile
# Add before CMD
RUN python3 -c "from transformers import Sam3Model; Sam3Model.from_pretrained('facebook/sam3')"
```

### WebRTC Connection Fails

**Check:**
1. HTTPS required for WebRTC (HF provides this)
2. STUN/TURN servers accessible
3. Firewall allows WebRTC ports
4. Browser supports WebRTC

## 🔐 Security

### Private Space

Make your Space private in settings:

```bash
# Access with token
curl -H "Authorization: Bearer hf_..." \
  https://daveyri-samx.hf.space/health
```

### Rate Limiting

Add to `server.py`:

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/v1/image/segment")
@limiter.limit("10/minute")
async def image_segment(req: ImageSegmentRequest):
    ...
```

### API Keys

Add authentication middleware:

```python
from fastapi import Header, HTTPException

async def verify_token(x_api_key: str = Header(...)):
    if x_api_key != os.getenv("API_KEY"):
        raise HTTPException(status_code=401)
```

## 📈 Scaling

### Horizontal Scaling

Deploy multiple Spaces behind a load balancer:

```
Load Balancer
├── SAMX-1 (A10G)
├── SAMX-2 (A10G)
└── SAMX-3 (A10G)
```

### Vertical Scaling

Upgrade GPU in Space settings:
- A10G (24GB) → A100 (40GB/80GB)
- A100 → H100 (80GB)

### Batch Processing

Use batch endpoint for better throughput:

```python
# Process 4 images in one request
result = client.image_segment_batch(
    images=[img1, img2, img3, img4],
    texts=["person", "car", "dog", "cat"]
)
```

## 🔄 Updates

### Update Deployment

```bash
cd SAMX
# Make changes
git add .
git commit -m "Update: ..."
git push
```

HF will automatically rebuild and redeploy.

### Zero-Downtime Updates

1. Create new Space (SAMX-v2)
2. Deploy new version
3. Test thoroughly
4. Switch traffic
5. Deprecate old Space

## 📊 Performance Tuning

### Optimize Docker Build

```dockerfile
# Use build cache effectively
COPY requirements.txt .
RUN pip install -r requirements.txt
# Copy code last (changes frequently)
COPY . .
```

### Reduce Image Size

```dockerfile
# Multi-stage build
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS builder
# ... build steps ...

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
COPY --from=builder /app /app
```

### GPU Memory Management

```python
# In sam3_core.py
def cleanup_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()

# Call after large operations
```

## 🌐 Custom Domain

Point your domain to HF Space:

1. Add CNAME record: `api.yourdomain.com` → `daveyri-samx.hf.space`
2. Configure in Space settings
3. Wait for DNS propagation

## 📝 Maintenance

### Regular Tasks

- Monitor GPU memory usage
- Check error logs weekly
- Update dependencies monthly
- Test API endpoints after updates
- Review performance metrics

### Backup

```bash
# Backup Space
git clone https://huggingface.co/spaces/daveyRI/SAMX SAMX-backup
```

## 🆘 Support

- **HF Community**: https://huggingface.co/spaces/daveyRI/SAMX/discussions
- **Docker Issues**: Check logs first
- **API Issues**: Test with curl before SDK
- **GPU Issues**: Verify nvidia-smi works

## ✅ Deployment Checklist

- [ ] Dockerfile created
- [ ] .dockerignore configured
- [ ] requirements.txt updated
- [ ] server.py cleaned (no Gradio)
- [ ] README.md updated with Docker SDK
- [ ] Local testing passed
- [ ] Pushed to HF Space
- [ ] GPU attached in settings
- [ ] Build completed successfully
- [ ] Health check returns 200
- [ ] API docs accessible
- [ ] Test segmentation request works
- [ ] WebRTC endpoint tested (optional)
- [ ] Documentation updated
- [ ] Monitoring configured

---

**You're now running production-grade SAM3 on Docker! 🚀**

