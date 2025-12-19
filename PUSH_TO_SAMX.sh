#!/bin/bash
# PUSH_TO_SAMX.sh
# Quick script to push Docker deployment to Hugging Face SAMX Space

set -e

echo "🚀 SAM3 Docker Deployment → SAMX Space"
echo "========================================"
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Configuration
SAMX_REPO="https://huggingface.co/spaces/daveyRI/SAMX"
SAMX_DIR="../SAMX"

# Files to copy
FILES=(
    "Dockerfile"
    ".dockerignore"
    "requirements.txt"
    "server.py"
    "sam3_core.py"
    "sam3_api.py"
    "sam3_stream.py"
    "README.md"
    "sam3_client.py"
    "sam3Client.ts"
    "openapi.yaml"
    "DOCKER_DEPLOYMENT.md"
    "webrtc_example.html"
)

echo -e "${YELLOW}Step 1: Clone SAMX Space${NC}"
if [ -d "$SAMX_DIR" ]; then
    echo "SAMX directory already exists. Pulling latest..."
    cd "$SAMX_DIR"
    git pull
    cd -
else
    echo "Cloning SAMX repository..."
    git clone "$SAMX_REPO" "$SAMX_DIR"
fi
echo -e "${GREEN}✅ Repository ready${NC}"
echo ""

echo -e "${YELLOW}Step 2: Copy Docker files${NC}"
for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "Copying $file..."
        cp "$file" "$SAMX_DIR/"
    else
        echo -e "${RED}⚠️  Warning: $file not found${NC}"
    fi
done
echo -e "${GREEN}✅ Files copied${NC}"
echo ""

echo -e "${YELLOW}Step 3: Review changes${NC}"
cd "$SAMX_DIR"
echo "Changed files:"
git status --short
echo ""

read -p "Do you want to commit and push these changes? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted. You can manually commit from: $SAMX_DIR"
    exit 0
fi

echo -e "${YELLOW}Step 4: Commit changes${NC}"
git add .
git commit -m "Docker deployment: Pure FastAPI + WebRTC

- Remove Gradio dependencies
- Add native GPU management
- Add WebRTC streaming endpoints
- Add health/readiness probes
- Update documentation

Migration from HFSAM4D to clean Docker deployment."

echo -e "${GREEN}✅ Changes committed${NC}"
echo ""

echo -e "${YELLOW}Step 5: Push to Hugging Face${NC}"
git push

echo ""
echo "========================================"
echo -e "${GREEN}🎉 Deployment pushed successfully!${NC}"
echo ""
echo "Next steps:"
echo "1. Go to: https://huggingface.co/spaces/daveyRI/SAMX"
echo "2. Wait for Docker build (~5-10 minutes)"
echo "3. Configure GPU in Space settings (A10G recommended)"
echo "4. Test endpoints:"
echo "   - Health: https://daveyri-samx.hf.space/health"
echo "   - Docs: https://daveyri-samx.hf.space/docs"
echo "   - API: https://daveyri-samx.hf.space/v1/image/segment"
echo ""
echo -e "${YELLOW}Monitor build progress in the Space logs tab${NC}"

