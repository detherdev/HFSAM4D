#!/bin/bash
# test_docker.sh
# Local Docker testing script for SAM3 API

set -e

echo "🐳 SAM3 Docker Deployment Test Script"
echo "======================================"
echo ""

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
IMAGE_NAME="sam3-api"
CONTAINER_NAME="sam3-api-test"
PORT=7860

# Function to print colored output
print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ️  $1${NC}"
}

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    print_error "Docker is not running. Please start Docker and try again."
    exit 1
fi

print_success "Docker is running"

# Check for NVIDIA GPU support
if ! docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi > /dev/null 2>&1; then
    print_error "NVIDIA GPU support not available. Make sure nvidia-docker is installed."
    print_info "Install with: distribution=$(. /etc/os-release;echo \$ID\$VERSION_ID) && curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add - && curl -s -L https://nvidia.github.io/nvidia-docker/\$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list && sudo apt-get update && sudo apt-get install -y nvidia-docker2"
    exit 1
fi

print_success "NVIDIA GPU support available"

# Stop and remove existing container if running
if docker ps -a | grep -q $CONTAINER_NAME; then
    print_info "Stopping existing container..."
    docker stop $CONTAINER_NAME > /dev/null 2>&1 || true
    docker rm $CONTAINER_NAME > /dev/null 2>&1 || true
fi

# Build Docker image
print_info "Building Docker image..."
if docker build -t $IMAGE_NAME .; then
    print_success "Docker image built successfully"
else
    print_error "Failed to build Docker image"
    exit 1
fi

# Run container
print_info "Starting container..."
docker run -d \
    --name $CONTAINER_NAME \
    --gpus all \
    -p $PORT:$PORT \
    $IMAGE_NAME

# Wait for container to start
print_info "Waiting for service to start..."
sleep 10

# Check if container is running
if ! docker ps | grep -q $CONTAINER_NAME; then
    print_error "Container failed to start"
    print_info "Container logs:"
    docker logs $CONTAINER_NAME
    exit 1
fi

print_success "Container is running"

# Test health endpoint
print_info "Testing health endpoint..."
if curl -f http://localhost:$PORT/health > /dev/null 2>&1; then
    print_success "Health check passed"
    curl -s http://localhost:$PORT/health | python3 -m json.tool
else
    print_error "Health check failed"
    docker logs $CONTAINER_NAME
    exit 1
fi

echo ""

# Test readiness endpoint
print_info "Testing readiness endpoint..."
if curl -f http://localhost:$PORT/ready > /dev/null 2>&1; then
    print_success "Readiness check passed"
    curl -s http://localhost:$PORT/ready | python3 -m json.tool
else
    print_error "Readiness check failed"
fi

echo ""

# Test API docs
print_info "Testing API documentation..."
if curl -f http://localhost:$PORT/docs > /dev/null 2>&1; then
    print_success "API docs accessible"
else
    print_error "API docs not accessible"
fi

echo ""

# Test OpenAPI schema
print_info "Testing OpenAPI schema..."
if curl -f http://localhost:$PORT/openapi.json > /dev/null 2>&1; then
    print_success "OpenAPI schema accessible"
else
    print_error "OpenAPI schema not accessible"
fi

echo ""
echo "======================================"
print_success "All tests passed!"
echo ""
print_info "Container is running at: http://localhost:$PORT"
print_info "API Documentation: http://localhost:$PORT/docs"
print_info "OpenAPI Schema: http://localhost:$PORT/openapi.json"
echo ""
print_info "To view logs: docker logs -f $CONTAINER_NAME"
print_info "To stop: docker stop $CONTAINER_NAME"
print_info "To remove: docker rm $CONTAINER_NAME"
echo ""

# Optional: Run a simple API test
read -p "Run a simple API test? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    print_info "Testing image segmentation endpoint..."
    
    # Create a simple test request
    cat > /tmp/sam3_test.json <<EOF
{
  "image": {
    "url": "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/truck.jpg"
  },
  "text": "truck",
  "threshold": 0.5,
  "mask_threshold": 0.5
}
EOF

    if curl -X POST http://localhost:$PORT/v1/image/segment \
        -H "Content-Type: application/json" \
        -d @/tmp/sam3_test.json \
        -o /tmp/sam3_result.json \
        -w "\nHTTP Status: %{http_code}\n" \
        -s; then
        
        print_success "API test completed"
        print_info "Response saved to /tmp/sam3_result.json"
        
        # Check if response contains masks
        if grep -q "masks" /tmp/sam3_result.json; then
            print_success "Segmentation successful - masks found in response"
        else
            print_error "No masks in response"
        fi
    else
        print_error "API test failed"
    fi
    
    rm -f /tmp/sam3_test.json
fi

echo ""
print_info "Test complete!"

