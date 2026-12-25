#!/bin/sh
set -eu
IMAGE="${1:-quay.io/jdanek/vllm-glm54-gfx942:latest}"
cd "$(dirname "$0")/.."
docker build --platform linux/amd64 -f docker/Dockerfile -t "$IMAGE" .
docker push "$IMAGE"
