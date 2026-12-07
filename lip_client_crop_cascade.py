#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lip_client_crop_cascade.py

Base:
- struttura robusta derivata da lip_client.py
- inferenza sincrona, no multithread
- ROI globale croppata prima dell'inferenza
- salvataggio su S3 di:
    * ROI raw
    * ROI annotated
    * top-K patch dei detection sopra threshold

Output result-file:
- LIP_OK  -> nessuna detection sopra threshold
- LIP_NOK -> almeno una detection sopra threshold

Uso tipico:
- daemon mode con orchestrator
- save-on-defect per salvare solo quando c'è almeno una detection valida
- force-upload opzionale per debug

Patch logic:
- vengono salvati solo gli oggetti detectati con conf >= threshold
- ordinati per confidence desc
- salvati i primi top_k
- patch estratti con margine attorno al bbox
- patch standardizzati a patch_size x patch_size
"""

import os
import sys
import time
import argparse
import uuid
from ctypes import *
from typing import List, Optional, Deque, Tuple
from collections import deque
from datetime import datetime, timezone

import numpy as np
import cv2
import boto3
from botocore.exceptions import BotoCoreError, ClientError

sys.path.append("/opt/MVS/Samples/aarch64/Python/MvImport")
from MvCameraControl_class import *

from inference_sdk import InferenceHTTPClient


# =========================
# DEFAULTS
# =========================
DEFAULT_API_URL = "http://localhost:9001"
DEFAULT_API_KEY = "EC9puzE6crcRm7buAF1S"
DEFAULT_MODEL_ID = "big400-lip-insp-before-cleaning-da2vm/31"

DEFAULT_TH = 0.03
DURATION_S = 3.0
INFER_MAX_W = 1280
INFER_EVERY_N = 1

DEFAULT_FPS = 25.0
DEFAULT_EXPO_US = 10000.0
DEFAULT_GAIN = 0.0

DEFAULT_BUCKET = "bewtr-bottle-defect-validation"
DEFAULT_SITE = "nice"
DEFAULT_STATION = "lip"

DEFAULT_TOPK = 3
DEFAULT_PATCH_MARGIN = 0.35
DEFAULT_PATCH_SIZE = 224

DEFAULT_CROP_X0 = 0.00
DEFAULT_CROP_Y0 = 0.04
DEFAULT_CROP_X1 = 0.46
DEFAULT_CROP_Y1 = 0.98

WIN_NAME = "Lip Crop Cascade - HIK + Roboflow"
PIXEL_MONO8 = 0x01080001
PREFIX = "lip_client_crop_cascade"


# =========================
# UTILS
# =========================
def clamp(v, vmin, vmax):
    return max(vmin, min(v, vmax))


def normalize_conf(c):
    try:
        conf = float(c)
    except Exception:
        return 0.0
    return conf / 100.0 if conf > 1.0 else conf


def utc_now_str():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resize_keep_aspect(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img, 1.0
    scale = max_w / float(w)
    out = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return out, scale


def crop_roi_normalized(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    xx0 = int(clamp(round(x0 * w), 0, w - 1))
    yy0 = int(clamp(round(y0 * h), 0, h - 1))
    xx1 = int(clamp(round(x1 * w), xx0 + 1, w))
    yy1 = int(clamp(round(y1 * h), yy0 + 1, h))
    return img[yy0:yy1, xx0:xx1].copy(), (xx0, yy0, xx1, yy1)


def standardize_patch(patch: np.ndarray, patch_size: int):
    return cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)


def safe_imshow(headless: bool, win: str, img: np.ndarray):
    if headless:
        return
    cv2.imshow(win, img)


def safe_waitkey(headless: bool, delay_ms: int = 1) -> int:
    if headless:
        return -1
    return cv2.waitKey(delay_ms) & 0xFF


# =========================
# HIK CAMERA
# =========================
def frame_to_bgr(stOutFrame):
    info = stOutFrame.stFrameInfo
    w, h = info.nWidth, info.nHeight
    pt = info.enPixelType
    buf = string_at(stOutFrame.pBufAddr, info.nFrameLen)
    if pt == PIXEL_MONO8:
        img = np.frombuffer(buf, dtype=np.uint8, count=w * h).reshape(h, w)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise RuntimeError(f"PixelType non gestito: 0x{pt:x}. Imposta Mono8 o aggiungi demosaic.")


def set_exposure_us(cam, us):
    try:
        cam.MV_CC_SetEnumValue("ExposureAuto", 0)
    except Exception:
        pass
    cam.MV_CC_SetFloatValue("ExposureTime", float(us))


def get_exposure_us(cam):
    try:
        val = MVCC_FLOATVALUE()
        memset(byref(val), 0, sizeof(MVCC_FLOATVALUE))
        if cam.MV_CC_GetFloatValue("ExposureTime", val) == 0:
            return val.fCurValue
    except Exception:
        pass
    return None


def set_gain(cam, gain_val):
    try:
        cam.MV_CC_SetEnumValue("GainAuto", 0)
    except Exception:
        pass
    cam.MV_CC_SetFloatValue("Gain", float(gain_val))


def get_gain(cam):
    try:
        val = MVCC_FLOATVALUE()
        memset(byref(val), 0, sizeof(MVCC_FLOATVALUE))
        if cam.MV_CC_GetFloatValue("Gain", val) == 0:
            return val.fCurValue
    except Exception:
        pass
    return None


def fmt_expo_gain(cam, args):
    expo_now = get_exposure_us(cam)
    gain_now = get_gain(cam)
    expo = int(expo_now) if expo_now is not None else int(args.exposure_us)
    gain = float(gain_now) if gain_now is not None else float(args.gain)
    return expo, gain


def hik_open_by_index(idx: int, fps: float, exposure_us: float, gain_val: float):
    deviceList = MV_CC_DEVICE_INFO_LIST()
    ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, deviceList)
    if ret != 0 or deviceList.nDeviceNum == 0:
        raise RuntimeError(f"Enum devices fail or no device! ret=0x{ret:x}")
    if idx >= deviceList.nDeviceNum:
        raise RuntimeError(f"Device index {idx} out of range (found {deviceList.nDeviceNum})")

    cam = MvCamera()
    stDeviceList = cast(deviceList.pDeviceInfo[idx], POINTER(MV_CC_DEVICE_INFO)).contents
    if cam.MV_CC_CreateHandle(stDeviceList) != 0:
        raise RuntimeError("Create handle fail")
    if cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0) != 0:
        raise RuntimeError("Open device fail (già aperta?)")

    cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
    cam.MV_CC_SetEnumValue("PixelFormat", PIXEL_MONO8)

    try:
        cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
        cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(fps))
    except Exception:
        pass

    set_exposure_us(cam, exposure_us)
    set_gain(cam, gain_val)

    if cam.MV_CC_StartGrabbing() != 0:
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        raise RuntimeError("Start grabbing fail")
    return cam


def hik_grab_one(cam, timeout_ms=800):
    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))
    ret = cam.MV_CC_GetImageBuffer(stOutFrame, timeout_ms)
    if ret != 0:
        return None
    try:
        return frame_to_bgr(stOutFrame)
    finally:
        cam.MV_CC_FreeImageBuffer(stOutFrame)


def hik_close(cam):
    try:
        cam.MV_CC_StopGrabbing()
    except Exception:
        pass
    try:
        cam.MV_CC_CloseDevice()
    except Exception:
        pass
    try:
        cam.MV_CC_DestroyHandle()
    except Exception:
        pass


# =========================
# DRAW / HUD
# =========================
class FPSMeter:
    def __init__(self, window: int = 30):
        self.ts: Deque[float] = deque(maxlen=max(5, int(window)))

    def tick(self) -> float:
        now = time.time()
        self.ts.append(now)
        if len(self.ts) < 2:
            return 0.0
        dt = self.ts[-1] - self.ts[0]
        if dt <= 1e-9:
            return 0.0
        return (len(self.ts) - 1) / dt


def draw_hud(img, lines: List[str], origin=(12, 18), line_h=22,
             font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.55, thickness=1):
    if not lines:
        return

    x, y = origin
    max_w = 0
    for t in lines:
        (tw, _), _ = cv2.getTextSize(t, font, scale, thickness)
        max_w = max(max_w, tw)

    box_w = max_w + 16
    box_h = len(lines) * line_h + 12

    overlay = img.copy()
    cv2.rectangle(overlay, (x - 6, y - 14), (x - 6 + box_w, y - 14 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    yy = y
    for t in lines:
        cv2.putText(img, t, (x, yy), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        yy += line_h


def draw_predictions_red(img, preds, th: float):
    if not preds or "predictions" not in preds:
        return img

    out = img.copy()
    h, w = out.shape[:2]

    for p in preds["predictions"]:
        conf = normalize_conf(p.get("confidence", 0.0))
        if conf < th:
            continue

        x = p.get("x")
        y = p.get("y")
        ww = p.get("width")
        hh = p.get("height")
        cls = p.get("class", "defect")

        if None in (x, y, ww, hh):
            continue

        x_min = int(x - ww / 2)
        y_min = int(y - hh / 2)
        x_max = int(x + ww / 2)
        y_max = int(y + hh / 2)

        x_min = clamp(x_min, 0, w - 1)
        y_min = clamp(y_min, 0, h - 1)
        x_max = clamp(x_max, 0, w - 1)
        y_max = clamp(y_max, 0, h - 1)

        color = (0, 0, 255)
        cv2.rectangle(out, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(
            out,
            f"{cls} {conf:.2f}",
            (x_min, max(0, y_min - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return out


# =========================
# DETECTION HELPERS
# =========================
def extract_candidates(preds, th: float):
    if not preds or "predictions" not in preds:
        return []

    out = []
    for p in preds["predictions"]:
        conf = normalize_conf(p.get("confidence", 0.0))
        if conf < th:
            continue

        x = p.get("x")
        y = p.get("y")
        ww = p.get("width")
        hh = p.get("height")
        cls = p.get("class", "defect")

        if None in (x, y, ww, hh):
            continue

        out.append({
            "confidence": conf,
            "class": cls,
            "x": float(x),
            "y": float(y),
            "width": float(ww),
            "height": float(hh),
        })

    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out


def any_detection(candidates: List[dict]) -> bool:
    return len(candidates) > 0


def crop_patch_with_margin(img: np.ndarray, det: dict, margin_ratio: float):
    h, w = img.shape[:2]

    x = det["x"]
    y = det["y"]
    bw = det["width"]
    bh = det["height"]

    mx = bw * margin_ratio
    my = bh * margin_ratio

    x_min = int(round(x - bw / 2 - mx))
    y_min = int(round(y - bh / 2 - my))
    x_max = int(round(x + bw / 2 + mx))
    y_max = int(round(y + bh / 2 + my))

    x_min = clamp(x_min, 0, w - 1)
    y_min = clamp(y_min, 0, h - 1)
    x_max = clamp(x_max, x_min + 1, w)
    y_max = clamp(y_max, y_min + 1, h)

    patch = img[y_min:y_max, x_min:x_max].copy()
    return patch, (x_min, y_min, x_max, y_max)


# =========================
# S3 HELPERS
# =========================
def s3_put_jpg(s3_client, bucket: str, key: str, bgr_img: np.ndarray, extra_tags: Optional[dict] = None):
    ok, enc = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    body = enc.tobytes()

    tag_str = None
    if extra_tags:
        def esc(x): return str(x).replace(" ", "_")
        tag_str = "&".join([f"{esc(k)}={esc(v)}" for k, v in extra_tags.items()])

    kwargs = {
        "Bucket": bucket,
        "Key": key,
        "Body": body,
        "ContentType": "image/jpeg",
    }
    if tag_str:
        kwargs["Tagging"] = tag_str

    s3_client.put_object(**kwargs)


def upload_detection_bundle_to_s3(
    s3,
    args,
    roi_raw: np.ndarray,
    roi_annotated: np.ndarray,
    candidates: List[dict],
    infer_ms: Optional[float],
    expo: int,
    gain: float,
    fps_real: float,
    frame_id: int,
):
    ts = utc_now_str()
    ev = uuid.uuid4().hex[:12]
    base = f"{args.site}/{args.station}"

    # max 10 tags per S3 object
    common_tags = {
        "site": args.site,
        "station": args.station,
        "model": args.model,
        "th": f"{args.th:.3f}",
        "expo_us": str(expo),
        "gain": f"{gain:.2f}",
        "frame_id": str(frame_id),
    }
    if infer_ms is not None:
        common_tags["infer_ms"] = f"{infer_ms:.1f}"
    common_tags["num_cand"] = str(len(candidates))  # shortened key name

    raw_key = f"{base}/raw/{ts}_{ev}.jpg"
    ann_key = f"{base}/annotated/{ts}_{ev}.jpg"

    print(f"[{PREFIX}] upload bundle called", file=sys.stderr)
    print(f"[{PREFIX}] num_candidates={len(candidates)} top_k={args.top_k}", file=sys.stderr)
    print(f"[{PREFIX}] saving RAW -> s3://{args.bucket}/{raw_key}", file=sys.stderr)
    print(f"[{PREFIX}] saving ANN -> s3://{args.bucket}/{ann_key}", file=sys.stderr)

    s3_put_jpg(s3, args.bucket, raw_key, roi_raw, extra_tags=common_tags)
    s3_put_jpg(s3, args.bucket, ann_key, roi_annotated, extra_tags=common_tags)

    saved_patch_count = 0

    for idx, det in enumerate(candidates[:max(1, args.top_k)]):
        print(
            f"[{PREFIX}] patch candidate idx={idx} "
            f"class={det['class']} conf={det['confidence']:.4f} "
            f"x={det['x']:.1f} y={det['y']:.1f} "
            f"w={det['width']:.1f} h={det['height']:.1f}",
            file=sys.stderr
        )

        try:
            patch_raw, bbox = crop_patch_with_margin(roi_raw, det, args.patch_margin)
        except Exception as e:
            print(f"[{PREFIX}] crop_patch_with_margin FAILED idx={idx}: {e}", file=sys.stderr)
            continue

        print(
            f"[{PREFIX}] patch bbox={bbox} "
            f"shape={None if patch_raw is None else patch_raw.shape} "
            f"size={None if patch_raw is None else patch_raw.size}",
            file=sys.stderr
        )

        if patch_raw is None or patch_raw.size == 0:
            print(f"[{PREFIX}] patch skipped because empty idx={idx}", file=sys.stderr)
            continue

        try:
            patch_std = standardize_patch(patch_raw, args.patch_size)
        except Exception as e:
            print(f"[{PREFIX}] standardize_patch FAILED idx={idx}: {e}", file=sys.stderr)
            continue

        # keep patch tags <= 10
        patch_tags = {
            "site": args.site,
            "station": args.station,
            "model": args.model,
            "frame_id": str(frame_id),
            "type": "patch",
            "rank": str(idx),
            "class": str(det["class"]),
            "conf": f"{det['confidence']:.4f}",
            "bbox": f"{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}",
        }

        patch_key = (
            f"{base}/patch/"
            f"{ts}_{ev}_k{idx}_c{det['confidence']:.3f}_{str(det['class']).replace(' ', '_')}.jpg"
        )

        print(f"[{PREFIX}] saving PATCH -> s3://{args.bucket}/{patch_key}", file=sys.stderr)

        try:
            s3_put_jpg(s3, args.bucket, patch_key, patch_std, extra_tags=patch_tags)
            saved_patch_count += 1
            print(
                f"[{PREFIX}] patch upload OK idx={idx} "
                f"shape_raw={patch_raw.shape} shape_std={patch_std.shape}",
                file=sys.stderr
            )
        except Exception as e:
            print(f"[{PREFIX}] patch upload FAILED idx={idx}: {e}", file=sys.stderr)

    print(
        f"[{PREFIX}] S3 saved summary:\n"
        f"  RAW: s3://{args.bucket}/{raw_key}\n"
        f"  ANN: s3://{args.bucket}/{ann_key}\n"
        f"  PATCHES_REQUESTED: {min(len(candidates), max(1, args.top_k))}\n"
        f"  PATCHES_SAVED: {saved_patch_count}",
        file=sys.stderr,
    )


# =========================
# ARGPARSE
# =========================
def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--cam-index", type=int, default=2)
    ap.add_argument("--api-url", default=os.getenv("RF_API_URL", DEFAULT_API_URL))
    ap.add_argument("--api-key", default=os.getenv("RF_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--model", default=os.getenv("RF_MODEL_ID", DEFAULT_MODEL_ID))
    ap.add_argument("--th", type=float, default=float(os.getenv("RF_TH", DEFAULT_TH)))
    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--save-last", default=None)
    ap.add_argument("--debug", action="store_true")

    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--exposure-us", type=float, default=DEFAULT_EXPO_US)
    ap.add_argument("--gain", type=float, default=DEFAULT_GAIN)

    ap.add_argument("--daemon", action="store_true")
    ap.add_argument("--trigger-file", default="/tmp/lip_go")
    ap.add_argument("--result-file", default="/tmp/lip_res")
    ap.add_argument("--headless", action="store_true")

    ap.add_argument("--bucket", default=os.getenv("AWS_S3_BUCKET", DEFAULT_BUCKET))
    ap.add_argument("--site", default=os.getenv("PLANT_SITE", DEFAULT_SITE))
    ap.add_argument("--station", default=os.getenv("CAM_STATION", DEFAULT_STATION))

    ap.add_argument("--save-on-defect", action="store_true", default=False)
    ap.add_argument("--force-upload", action="store_true")

    ap.add_argument("--top-k", type=int, default=DEFAULT_TOPK)
    ap.add_argument("--patch-margin", type=float, default=DEFAULT_PATCH_MARGIN)
    ap.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)

    ap.add_argument("--crop-x0", type=float, default=DEFAULT_CROP_X0)
    ap.add_argument("--crop-y0", type=float, default=DEFAULT_CROP_Y0)
    ap.add_argument("--crop-x1", type=float, default=DEFAULT_CROP_X1)
    ap.add_argument("--crop-y1", type=float, default=DEFAULT_CROP_Y1)

    return ap.parse_args()


# =========================
# MAIN
# =========================
def main():
    args = parse_args()

    if not (0.0 <= args.crop_x0 < args.crop_x1 <= 1.0):
        raise ValueError("crop-x0/x1 non validi")
    if not (0.0 <= args.crop_y0 < args.crop_y1 <= 1.0):
        raise ValueError("crop-y0/y1 non validi")
    if args.top_k < 1:
        raise ValueError("top-k deve essere >= 1")
    if args.patch_size < 8:
        raise ValueError("patch-size troppo piccolo")

    client = InferenceHTTPClient(api_url=args.api_url, api_key=args.api_key)
    s3 = boto3.client("s3", region_name="eu-north-1")

    print(
        f"[{PREFIX}] headless={args.headless} save_on_defect={args.save_on_defect} "
        f"force_upload={args.force_upload} bucket={args.bucket} "
        f"site={args.site} station={args.station} "
        f"crop=({args.crop_x0:.2f},{args.crop_y0:.2f},{args.crop_x1:.2f},{args.crop_y1:.2f}) "
        f"top_k={args.top_k} patch_margin={args.patch_margin:.2f} patch_size={args.patch_size}",
        file=sys.stderr
    )

    try:
        period_us = 1e6 / float(args.fps)
        if args.exposure_us > period_us:
            print(
                f"[WARN] Exposure ({args.exposure_us} µs) > frame period ~{int(period_us)} µs @ {args.fps:.1f} FPS.",
                file=sys.stderr
            )
    except Exception:
        pass

    MvCamera.MV_CC_Initialize()
    try:
        cam = hik_open_by_index(args.cam_index, fps=args.fps,
                                exposure_us=args.exposure_us, gain_val=args.gain)
    except Exception as e:
        print(f"[{PREFIX}] open error: {e}", file=sys.stderr)
        MvCamera.MV_CC_Finalize()
        sys.exit(2)

    fpsm = FPSMeter(window=30)
    last_infer_ms: Optional[float] = None

    def hud_lines(mode: str, run_s: float, fps_real: float, expo: int, gain: float,
                  infer_ms: Optional[float], num_candidates: int):
        return [
            f"{mode} runtime={run_s:5.2f}s fps={fps_real:5.1f}",
            f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
            f"model={args.model}",
            f"TH={args.th:.3f} infer_ms={infer_ms:.1f}" if infer_ms is not None else f"TH={args.th:.3f} infer_ms=--",
            f"cand={num_candidates} top_k={args.top_k} patch={args.patch_size}",
        ]

    try:
        if not args.headless:
            cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN_NAME, 1280, 800)

        if not args.daemon:
            t0 = time.time()
            frame_id = 0
            found_defect = False
            saved_this_run = False
            last_view = None

            while (time.time() - t0) < args.duration:
                img = hik_grab_one(cam, timeout_ms=800)
                if img is None:
                    if safe_waitkey(args.headless, 1) == ord('q'):
                        break
                    continue

                frame_id += 1
                fps_real = fpsm.tick()

                roi_raw, _ = crop_roi_normalized(img, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
                roi_work, _ = resize_keep_aspect(roi_raw, INFER_MAX_W)

                preds = None
                candidates: List[dict] = []
                try:
                    t_inf0 = time.perf_counter()
                    preds = client.infer(roi_work, model_id=args.model)
                    last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                    candidates = extract_candidates(preds, args.th)
                except Exception as e:
                    print(f"[{PREFIX}] inference error: {e}", file=sys.stderr)

                roi_annotated = draw_predictions_red(roi_work, preds, args.th)
                defect_now = any_detection(candidates)
                if defect_now:
                    found_defect = True

                expo, gain = fmt_expo_gain(cam, args)
                run_s = time.time() - t0

                if not args.headless:
                    draw_hud(
                        roi_annotated,
                        hud_lines("RUN", run_s, fps_real, expo, gain, last_infer_ms, len(candidates))
                    )

                should_upload = False
                if args.save_on_defect and defect_now:
                    should_upload = True
                if args.force_upload:
                    should_upload = True

                if should_upload and not saved_this_run:
                    try:
                        upload_detection_bundle_to_s3(
                            s3=s3,
                            args=args,
                            roi_raw=roi_work.copy(),
                            roi_annotated=roi_annotated.copy(),
                            candidates=candidates,
                            infer_ms=last_infer_ms,
                            expo=expo,
                            gain=gain,
                            fps_real=fps_real,
                            frame_id=frame_id,
                        )
                        saved_this_run = True
                    except (BotoCoreError, ClientError, Exception) as e:
                        print(f"[{PREFIX}] S3 upload error: {e}", file=sys.stderr)

                safe_imshow(args.headless, WIN_NAME, roi_annotated)
                last_view = roi_annotated

                if safe_waitkey(args.headless, 1) == ord('q'):
                    break

            if args.save_last and last_view is not None:
                try:
                    cv2.imwrite(args.save_last, last_view)
                except Exception as e:
                    print(f"[{PREFIX}] save_last error: {e}", file=sys.stderr)

            print("LIP_NOK" if found_defect else "LIP_OK")
            sys.exit(0)

        else:
            print(f"[{PREFIX}] DAEMON mode. Trigger='{args.trigger_file}' Result='{args.result_file}'", file=sys.stderr)
            idle_t0 = time.time()

            while True:
                img = hik_grab_one(cam, timeout_ms=800)
                if img is not None:
                    fps_real = fpsm.tick()
                    roi_idle, _ = crop_roi_normalized(img, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
                    view, _ = resize_keep_aspect(roi_idle, INFER_MAX_W)
                    expo, gain = fmt_expo_gain(cam, args)
                    run_s = time.time() - idle_t0

                    if not args.headless:
                        draw_hud(
                            view,
                            hud_lines("IDLE", run_s, fps_real, expo, gain, last_infer_ms, 0)
                        )
                        safe_imshow(args.headless, WIN_NAME, view)

                if os.path.exists(args.trigger_file):
                    try:
                        os.remove(args.trigger_file)
                    except Exception:
                        pass

                    t0 = time.time()
                    frame_id = 0
                    found_defect = False
                    saved_this_run = False
                    fpsm = FPSMeter(window=30)

                    while (time.time() - t0) < args.duration:
                        img = hik_grab_one(cam, timeout_ms=800)
                        if img is None:
                            if safe_waitkey(args.headless, 1) == ord('q'):
                                break
                            continue

                        frame_id += 1
                        fps_real = fpsm.tick()

                        roi_raw, _ = crop_roi_normalized(img, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
                        roi_work, _ = resize_keep_aspect(roi_raw, INFER_MAX_W)

                        preds = None
                        candidates: List[dict] = []
                        try:
                            t_inf0 = time.perf_counter()
                            preds = client.infer(roi_work, model_id=args.model)
                            last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                            candidates = extract_candidates(preds, args.th)
                        except Exception as e:
                            print(f"[{PREFIX}] inference error: {e}", file=sys.stderr)

                        roi_annotated = draw_predictions_red(roi_work, preds, args.th)
                        defect_now = any_detection(candidates)
                        if defect_now:
                            found_defect = True

                        expo, gain = fmt_expo_gain(cam, args)
                        run_s = time.time() - t0

                        if not args.headless:
                            draw_hud(
                                roi_annotated,
                                hud_lines("RUN", run_s, fps_real, expo, gain, last_infer_ms, len(candidates))
                            )
                            safe_imshow(args.headless, WIN_NAME, roi_annotated)

                        should_upload = False
                        if args.save_on_defect and defect_now:
                            should_upload = True
                        if args.force_upload:
                            should_upload = True

                        if should_upload and not saved_this_run:
                            try:
                                upload_detection_bundle_to_s3(
                                    s3=s3,
                                    args=args,
                                    roi_raw=roi_work.copy(),
                                    roi_annotated=roi_annotated.copy(),
                                    candidates=candidates,
                                    infer_ms=last_infer_ms,
                                    expo=expo,
                                    gain=gain,
                                    fps_real=fps_real,
                                    frame_id=frame_id,
                                )
                                saved_this_run = True
                            except (BotoCoreError, ClientError, Exception) as e:
                                print(f"[{PREFIX}] S3 upload error: {e}", file=sys.stderr)

                        if safe_waitkey(args.headless, 1) == ord('q'):
                            break

                    token = "LIP_NOK" if found_defect else "LIP_OK"
                    print(token)
                    try:
                        with open(args.result_file, "w") as f:
                            f.write(token + "\n")
                    except Exception as e:
                        print(f"[{PREFIX}] write result-file error: {e}", file=sys.stderr)

                    idle_t0 = time.time()
                    fpsm = FPSMeter(window=30)

                if not args.headless and safe_waitkey(args.headless, 1) == ord('q'):
                    break

    finally:
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        try:
            hik_close(cam)
        except Exception:
            pass
        try:
            MvCamera.MV_CC_Finalize()
        except Exception:
            pass


if __name__ == "__main__":
    main()