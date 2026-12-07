#!/usr/bin/env bash
# Python environment of the v2 stack (.venv-edge). Safe to run again.
# TensorRT comes with JetPack (python3-libnvinfer) and is linked into the venv, not installed from pip.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv-edge ] || python3 -m venv .venv-edge
.venv-edge/bin/pip install -q --upgrade pip
.venv-edge/bin/pip install -q -r requirements-edge.txt
SP=$(.venv-edge/bin/python -c "import site; print(site.getsitepackages()[0])")
for p in tensorrt tensorrt_dispatch tensorrt_lean; do
  [ -e /usr/lib/python3.10/dist-packages/$p ] && ln -sfn /usr/lib/python3.10/dist-packages/$p "$SP/$p"
done
.venv-edge/bin/python -c "import numpy, cv2, yaml, boto3, pymodbus, tensorrt as trt; print('ok: numpy', numpy.__version__, 'cv2', cv2.__version__, 'tensorrt', trt.__version__)"
