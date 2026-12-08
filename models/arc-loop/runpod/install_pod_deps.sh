#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -e '.[online,test]'
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
