#!/bin/bash

# Quick start script for SQL RAG Agent

set -e

echo "=================================================="
echo "SQL RAG Agent - Quick Start"
echo "=================================================="
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "✓ Created .env file"
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and add your LLM API key!"
    echo "   Example: LLM_API_KEY=sk-your-key-here"
    echo ""
    read -p "Press Enter after editing .env file..."
fi

# Check if Podman is installed and running
if ! command -v podman &> /dev/null; then
    echo "❌ Error: Podman is not installed. Please install Podman and try again."
    echo "   Install with: brew install podman"
    exit 1
fi

if ! podman info > /dev/null 2>&1; then
    echo "❌ Error: Podman machine is not running."
    echo "   Initialize with: podman machine init"
    echo "   Start with: podman machine start"
    exit 1
fi

# Check if podman-compose is available
if command -v podman-compose &> /dev/null; then
    COMPOSE_CMD="podman-compose"
elif podman compose version &> /dev/null 2>&1; then
    COMPOSE_CMD="podman compose"
else
    echo "❌ Error: Neither podman-compose nor podman compose is available."
    echo "   Install podman-compose with: pip install podman-compose"
    echo "   Or upgrade Podman to 4.0+ for native compose support"
    exit 1
fi

echo "Starting services with Podman Compose..."
$COMPOSE_CMD up -d

echo ""
echo "Waiting for services to be healthy..."
sleep 10

# Check health
echo ""
echo "Checking API health..."
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "✓ API is healthy"
else
    echo "⚠️  API is not responding yet. Check logs with: $COMPOSE_CMD logs agent-api"
fi

echo ""
echo "=================================================="
echo "Services Started Successfully!"
echo "=================================================="
echo ""
echo "Available services:"
echo "  - API Server:    http://localhost:8000"
echo "  - PostgreSQL:    localhost:5432"
echo "  - pgBouncer:     localhost:6432"
echo ""
echo "Quick commands:"
echo "  - Health check:  curl http://localhost:8000/health"
echo "  - Test client:   python examples/test_client.py"
echo "  - View logs:     $COMPOSE_CMD logs -f agent-api"
echo "  - Stop services: $COMPOSE_CMD down"
echo ""
echo "Sample API request:"
echo "  curl -X POST http://localhost:8000/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"messages\":[{\"role\":\"user\",\"content\":\"How many customers?\"}]}'"
echo ""
echo "=================================================="
