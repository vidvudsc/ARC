#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
tar --exclude=__pycache__ --exclude='*.egg-info' -czf out/arc-loop-pod.tgz .gitignore README.md pyproject.toml config.json configs scripts runpod src tests
