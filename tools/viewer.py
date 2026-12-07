#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Live view of the last inspected frame of each station (boxes + HUD).

The vision service runs without windows; after every cycle it writes one JPEG per
station to /dev/shm/big400/. This viewer just shows those files, so it can be
opened and closed at any time without touching the inspection.

Needs OpenCV with GUI support, i.e. the v1 environment:
    .venv/bin/python tools/viewer.py            (q to quit)
"""
import glob
import os
import sys
import time

import cv2

DIR = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/big400"
seen = {}
print(f"watching {DIR} (q to quit)")
while True:
    for path in sorted(glob.glob(os.path.join(DIR, "*.jpg"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("."):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if seen.get(name) == mtime:
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        if name not in seen:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, 800, 600)
        seen[name] = mtime
        cv2.imshow(name, img)
    if cv2.waitKey(200) & 0xFF == ord("q"):
        break
    time.sleep(0.05)
cv2.destroyAllWindows()
