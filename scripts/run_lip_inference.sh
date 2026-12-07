#!/usr/bin/env bash
set -e

cd /home/nvidia/big400_bottle_inspection/inference_clients

# simula esattamente GNOME Terminal
source ~/.bashrc

source .venv/bin/activate
source scripts/env_mvs_user.sh

# exec python -u lip_client.py \
#   --daemon \
#   --cam-index 2 \
#   --fps 35.0 \
#   --api-url http://localhost:9001 \
#   --api-key EC9puzE6crcRm7buAF1S \
#   --model big400-lip-insp-before-cleaning-da2vm/31 \
#   --th 0.03 \
#   --trigger-file /tmp/lip_go \
#   --result-file /tmp/lip_res \
#   --save-on-defect \
#   --bucket bewtr-bottle-defect-validation \
#   --site nice \
#   --station lip \
  #--force-upload \
  # --headless


# exec python -u lip_client_crop_cascade.py \
#   --daemon \
#   --cam-index 2 \
#   --fps 35.0 \
#   --api-url http://localhost:9001 \
#   --api-key EC9puzE6crcRm7buAF1S \
#   --model big400-lip-insp-before-cleaning-da2vm/34 \
#   --th 0.03 \
#   --trigger-file /tmp/lip_go \
#   --result-file /tmp/lip_res \
#   --save-on-defect \
#   --bucket bewtr-bottle-defect-validation \
#   --site nice \
#   --station lip \
#   --top-k 3 \
#   --patch-margin 0.35 \
#   --patch-size 224 \
#   --crop-x0 0.00 --crop-y0 0.04 --crop-x1 0.46 --crop-y1 0.98 \
#   --headless \
  #--force-upload \

exec python -u lip_client_cascade_det_cla.py \
  --daemon \
  --cam-index 2 \
  --fps 35.0 \
  --api-url http://localhost:9001 \
  --api-key EC9puzE6crcRm7buAF1S \
  --det-model big400-lip-insp-before-cleaning-da2vm/34 \
  --cla-model lip-crack-patch/1 \
  --det-th 0.03 \
  --cla-nok-th 0.50 \
  --trigger-file /tmp/lip_go \
  --result-file /tmp/lip_res \
  --save-on-defect \
  --bucket bewtr-bottle-defect-validation \
  --site nice \
  --station lip \
  --top-k 3 \
  --patch-margin 0.35 \
  --patch-size 224 \
  --crop-x0 0.00 --crop-y0 0.04 --crop-x1 0.46 --crop-y1 0.98
  #--headless
  # --force-upload
  



