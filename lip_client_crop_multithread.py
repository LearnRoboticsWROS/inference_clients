#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lip_client_crop_multithread.py

Obiettivi:
- crop fisso sulla zona sinistra del frame (ROI lip)
- acquisizione camera continua in thread separato
- inferenza multithread con coda bufferizzata
- compatibile con orchestrator basato su trigger-file / result-file
- supporto headless
- supporto upload S3 di raw+annotated sul primo difetto del ciclo

Note architetturali:
- Thread 1: grab continuo dalla camera -> aggiorna latest frame
- Fase RUN: producer prende sempre l'ultimo frame disponibile, lo croppa e lo mette in coda
- N worker fanno inferenza in parallelo sul server Roboflow locale
- Dopo la finestra di acquisizione (--duration), il client fa un piccolo "drain"
  della coda per --post-process-s secondi, poi chiude il ciclo e scrive LIP_OK/LIP_NOK

Importante:
- Questo migliora molto il campionamento temporale rispetto al loop sincrono.
- Il boost reale dipende anche da come il server Roboflow locale gestisce richieste concorrenti.
"""

import os
import sys
import time
import threading
import queue
from ctypes import *
from typing import List, Optional, Deque, Tuple, Dict, Any
import argparse
import numpy as np
import cv2
from collections import deque
import uuid
from datetime import datetime, timezone

# ====== AWS S3 ======
import boto3
from botocore.exceptions import BotoCoreError, ClientError

# ====== HIK SDK bindings ======
sys.path.append("/opt/MVS/Samples/aarch64/Python/MvImport")
from MvCameraControl_class import *

# ====== Roboflow Inference ======
from inference_sdk import InferenceHTTPClient


# ---------- CONFIG DI DEFAULT ----------
DEFAULT_API_URL = "http://localhost:9001"
DEFAULT_API_KEY = "EC9puzE6crcRm7buAF1S"
DEFAULT_MODEL_ID = "big400-lip-insp-before-cleaning-da2vm/9"
DEFAULT_TH = 0.10

DURATION_S = 3.0
DEFAULT_POST_PROCESS_S = 0.20

DEFAULT_FPS = 25.0
DEFAULT_EXPO_US = 10000.0
DEFAULT_GAIN = 0.0

DEFAULT_INFER_MAX_W = 896
DEFAULT_QUEUE_SIZE = 16
DEFAULT_NUM_WORKERS = 2
DEFAULT_IDLE_SLEEP_S = 0.002

# ROI stimata in coordinate normalizzate [0..1]
# tarata grossolanamente sui tuoi screenshot: parte sinistra, quasi tutta l'altezza
DEFAULT_CROP_X0 = 0.00
DEFAULT_CROP_Y0 = 0.04
DEFAULT_CROP_X1 = 0.46
DEFAULT_CROP_Y1 = 0.98

# ---------- AWS defaults ----------
DEFAULT_BUCKET = "bewtr-bottle-defect-validation"
DEFAULT_SITE = "nice"
DEFAULT_STATION = "lip"

# ---------- UI ----------
WIN_NAME = "Lip Inspection - HIK + Roboflow (crop + multithread)"
PIXEL_MONO8 = 0x01080001
PREFIX = "lip_client_mt"


def clamp(v, vmin, vmax):
    return max(vmin, min(v, vmax))


def resize_keep_aspect(img, max_w):
    h, w = img.shape[:2]
    if max_w <= 0 or w <= max_w:
        return img, 1.0
    scale = max_w / float(w)
    out = cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )
    return out, scale


def frame_to_bgr(stOutFrame):
    info = stOutFrame.stFrameInfo
    w, h = info.nWidth, info.nHeight
    pt = info.enPixelType
    buf = string_at(stOutFrame.pBufAddr, info.nFrameLen)
    if pt == PIXEL_MONO8:
        img = np.frombuffer(buf, dtype=np.uint8, count=w * h).reshape(h, w)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise RuntimeError(f"PixelType non gestito: 0x{pt:x}. Imposta Mono8 o aggiungi demosaic.")


def normalize_conf(c):
    try:
        conf = float(c)
    except Exception:
        return 0.0
    return conf / 100.0 if conf > 1.0 else conf


def crop_roi_normalized(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    xx0 = int(clamp(round(x0 * w), 0, w - 1))
    yy0 = int(clamp(round(y0 * h), 0, h - 1))
    xx1 = int(clamp(round(x1 * w), xx0 + 1, w))
    yy1 = int(clamp(round(y1 * h), yy0 + 1, h))
    return img[yy0:yy1, xx0:xx1].copy(), (xx0, yy0, xx1, yy1)


# ---------- HUD helpers ----------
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


def draw_predictions(img, preds, th: float, ok_classes: Optional[List[str]] = None):
    if not preds or "predictions" not in preds:
        return
    wl = set([c.strip().lower() for c in (ok_classes or []) if c.strip()]) if ok_classes else set()
    h, w = img.shape[:2]
    for p in preds["predictions"]:
        conf = normalize_conf(p.get("confidence", 0.0))
        if conf < th:
            continue
        x = p.get("x")
        y = p.get("y")
        ww = p.get("width")
        hh = p.get("height")
        cls = p.get("class", "obj")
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
        cls_norm = str(cls).lower().replace(" ", "")
        color = (0, 255, 0) if cls_norm in wl else (0, 0, 255)
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(
            img,
            f"{cls} {conf:.2f}",
            (x_min, max(0, y_min - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def any_defect(preds, th: float, ok_classes: Optional[List[str]], debug: bool = False):
    if not preds or "predictions" not in preds:
        return False
    wl = set([c.strip().lower() for c in (ok_classes or []) if c.strip()])
    for p in preds["predictions"]:
        conf = normalize_conf(p.get("confidence", 0.0))
        cls = str(p.get("class", "")).strip().lower()
        if debug:
            print(f"[debug] class={cls} conf={conf:.3f} th={th:.3f} in_wl={cls in wl}", file=sys.stderr)
        if conf >= th and (cls not in wl):
            return True
    return False


# ====== HIK helpers: Exposure & Gain ======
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


# ====== AWS S3 helpers ======
def utc_now_str():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def s3_put_jpg(s3_client, bucket: str, key: str, bgr_img: np.ndarray, extra_tags: Optional[dict] = None):
    ok, enc = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    body = enc.tobytes()

    tag_str = None
    if extra_tags:
        def esc(x): return str(x).replace(" ", "_")
        tag_str = "&".join([f"{esc(k)}={esc(v)}" for k, v in extra_tags.items()])

    kwargs = dict(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType="image/jpeg",
    )
    if tag_str:
        kwargs["Tagging"] = tag_str

    s3_client.put_object(**kwargs)


# ====== ARGPARSE ======
def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--cam-index", type=int, default=2)
    ap.add_argument("--api-url", default=os.getenv("RF_API_URL", DEFAULT_API_URL))
    ap.add_argument("--api-key", default=os.getenv("RF_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--model", default=os.getenv("RF_MODEL_ID", DEFAULT_MODEL_ID))
    ap.add_argument("--th", type=float, default=float(os.getenv("RF_TH", DEFAULT_TH)))
    ap.add_argument("--ok-classes", default="logo,logo_front")
    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--post-process-s", type=float, default=DEFAULT_POST_PROCESS_S)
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

    ap.add_argument("--infer-max-w", type=int, default=DEFAULT_INFER_MAX_W)
    ap.add_argument("--queue-size", type=int, default=DEFAULT_QUEUE_SIZE)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--idle-sleep-s", type=float, default=DEFAULT_IDLE_SLEEP_S)

    ap.add_argument("--crop-x0", type=float, default=DEFAULT_CROP_X0)
    ap.add_argument("--crop-y0", type=float, default=DEFAULT_CROP_Y0)
    ap.add_argument("--crop-x1", type=float, default=DEFAULT_CROP_X1)
    ap.add_argument("--crop-y1", type=float, default=DEFAULT_CROP_Y1)

    return ap.parse_args()


def fmt_expo_gain(cam, args):
    expo_now = get_exposure_us(cam)
    gain_now = get_gain(cam)
    expo = int(expo_now) if expo_now is not None else int(args.exposure_us)
    gain = float(gain_now) if gain_now is not None else float(args.gain)
    return expo, gain


def safe_imshow(headless: bool, win: str, img: np.ndarray):
    if not headless:
        cv2.imshow(win, img)


def safe_waitkey(headless: bool, delay_ms: int = 1) -> int:
    if headless:
        return -1
    return cv2.waitKey(delay_ms) & 0xFF


class SharedFrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.frame_id: int = 0
        self.ts: float = 0.0

    def update(self, frame: np.ndarray):
        with self.lock:
            self.frame = frame
            self.frame_id += 1
            self.ts = time.time()

    def snapshot(self):
        with self.lock:
            if self.frame is None:
                return None, 0, 0.0
            return self.frame.copy(), self.frame_id, self.ts


class FrameGrabber(threading.Thread):
    def __init__(self, cam, shared: SharedFrameBuffer, stop_evt: threading.Event, timeout_ms=800):
        super().__init__(daemon=True)
        self.cam = cam
        self.shared = shared
        self.stop_evt = stop_evt
        self.timeout_ms = timeout_ms
        self.grabbed_count = 0
        self.fail_count = 0

    def run(self):
        while not self.stop_evt.is_set():
            img = hik_grab_one(self.cam, timeout_ms=self.timeout_ms)
            if img is None:
                self.fail_count += 1
                continue
            self.shared.update(img)
            self.grabbed_count += 1


class CycleState:
    def __init__(self):
        self.lock = threading.Lock()
        self.found_defect = False
        self.saved_this_run = False
        self.upload_request: Optional[Dict[str, Any]] = None
        self.processed = 0
        self.infer_ms_values: List[float] = []
        self.last_view: Optional[np.ndarray] = None
        self.last_raw: Optional[np.ndarray] = None
        self.last_preds: Optional[dict] = None

    def set_defect(self):
        with self.lock:
            self.found_defect = True

    def request_upload_once(self, payload: Dict[str, Any]):
        with self.lock:
            if not self.saved_this_run:
                self.upload_request = payload
                self.saved_this_run = True
                return True
            return False

    def consume_upload_request(self):
        with self.lock:
            req = self.upload_request
            self.upload_request = None
            return req

    def add_processed(self, infer_ms: float, raw_img: np.ndarray, view_img: np.ndarray, preds: Optional[dict]):
        with self.lock:
            self.processed += 1
            self.infer_ms_values.append(float(infer_ms))
            self.last_raw = raw_img.copy()
            self.last_view = view_img.copy()
            self.last_preds = preds

    def summary(self):
        with self.lock:
            vals = list(self.infer_ms_values)
            return dict(
                found_defect=self.found_defect,
                saved_this_run=self.saved_this_run,
                processed=self.processed,
                avg_infer_ms=(sum(vals) / len(vals)) if vals else None,
                min_infer_ms=min(vals) if vals else None,
                max_infer_ms=max(vals) if vals else None,
                last_view=None if self.last_view is None else self.last_view.copy(),
            )


class InferenceWorker(threading.Thread):
    def __init__(
        self,
        worker_id: int,
        task_q: "queue.Queue[Optional[Dict[str, Any]]]",
        cycle_state: CycleState,
        args,
        ok_classes: List[str],
        upload_fn,
    ):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.task_q = task_q
        self.cycle_state = cycle_state
        self.args = args
        self.ok_classes = ok_classes
        self.upload_fn = upload_fn
        self.client = InferenceHTTPClient(api_url=args.api_url, api_key=args.api_key)
        self.stop_evt = threading.Event()

    def run(self):
        while not self.stop_evt.is_set():
            try:
                item = self.task_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                self.task_q.task_done()
                break

            raw_to_save = item["raw"]
            view = raw_to_save.copy()
            preds = None
            infer_ms = 0.0
            defect_now = False

            try:
                t0 = time.perf_counter()
                preds = self.client.infer(raw_to_save, model_id=self.args.model)
                infer_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                print(f"[{PREFIX}] worker {self.worker_id} inference error: {e}", file=sys.stderr)

            if preds:
                draw_predictions(view, preds, th=self.args.th, ok_classes=self.ok_classes)
                defect_now = any_defect(preds, th=self.args.th, ok_classes=self.ok_classes, debug=self.args.debug)
                if defect_now:
                    self.cycle_state.set_defect()

            self.cycle_state.add_processed(infer_ms, raw_to_save, view, preds)

            should_upload = False
            if self.args.save_on_defect and defect_now:
                should_upload = True
            if self.args.force_upload:
                should_upload = True

            if should_upload:
                self.cycle_state.request_upload_once({
                    "raw_img": raw_to_save.copy(),
                    "labeled_img": view.copy(),
                    "infer_ms": infer_ms,
                })

            self.task_q.task_done()


def upload_pair_to_s3(s3, args, raw_img, labeled_img, expo, gain, fps_real, infer_ms):
    ts = utc_now_str()
    ev = uuid.uuid4().hex[:12]

    base = f"{args.site}/{args.station}"
    raw_key = f"{base}/raw/{ts}_{ev}.jpg"
    lab_key = f"{base}/annotated/{ts}_{ev}.jpg"

    tags = {
        "site": args.site,
        "station": args.station,
        "model": args.model,
        "th": f"{args.th:.2f}",
        "expo_us": str(expo),
        "gain": f"{gain:.2f}",
        "infer_ms": f"{infer_ms:.1f}",
    }

    s3_put_jpg(s3, args.bucket, raw_key, raw_img, extra_tags=tags)
    s3_put_jpg(s3, args.bucket, lab_key, labeled_img, extra_tags=tags)

    print(
        f"[{PREFIX}] S3 saved:\n"
        f"  RAW: s3://{args.bucket}/{raw_key}\n"
        f"  LAB: s3://{args.bucket}/{lab_key}",
        file=sys.stderr
    )


def hud_lines(mode: str, run_s: float, fps_real: float, expo: int, gain: float,
              args, avg_infer_ms: Optional[float], qsize: int, processed: int):
    return [
        f"{mode} runtime={run_s:5.2f}s fps={fps_real:5.1f} q={qsize} proc={processed}",
        f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
        f"model={args.model}",
        f"TH={args.th:.2f} infer_ms(avg)={avg_infer_ms:.1f}" if avg_infer_ms is not None else
        f"TH={args.th:.2f} infer_ms(avg)=--",
    ]


def run_cycle(args, cam, shared: SharedFrameBuffer, s3, ok_classes: List[str], headless: bool):
    task_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=max(1, args.queue_size))
    cycle_state = CycleState()

    workers = [
        InferenceWorker(
            worker_id=i,
            task_q=task_q,
            cycle_state=cycle_state,
            args=args,
            ok_classes=ok_classes,
            upload_fn=None,
        )
        for i in range(max(1, args.num_workers))
    ]
    for w in workers:
        w.start()

    fpsm = FPSMeter(window=30)
    t0 = time.time()
    produced = 0
    last_seen_frame_id = -1
    last_ui = None

    # Produzione frame nella finestra RUN
    while (time.time() - t0) < args.duration:
        frame, frame_id, _ts = shared.snapshot()
        if frame is None:
            time.sleep(args.idle_sleep_s)
            continue

        if frame_id == last_seen_frame_id:
            time.sleep(args.idle_sleep_s)
            continue

        last_seen_frame_id = frame_id
        fps_real = fpsm.tick()

        roi, roi_px = crop_roi_normalized(
            frame,
            args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1
        )
        work_img, _ = resize_keep_aspect(roi, args.infer_max_w)

        payload = {
            "raw": work_img,
            "frame_id": frame_id,
            "ts": time.time(),
            "roi_px": roi_px,
        }

        try:
            task_q.put_nowait(payload)
            produced += 1
        except queue.Full:
            # Se la coda è piena, scartiamo il frame: meglio latest sampling che backlog
            pass

        # UI minimale durante RUN: mostra ultimo crop disponibile
        if not headless:
            last_ui = work_img.copy()
            expo, gain = fmt_expo_gain(cam, args)
            summ = cycle_state.summary()
            draw_hud(
                last_ui,
                hud_lines(
                    "RUN",
                    time.time() - t0,
                    fps_real,
                    expo,
                    gain,
                    args,
                    summ["avg_infer_ms"],
                    task_q.qsize(),
                    summ["processed"],
                ),
            )
            safe_imshow(headless, WIN_NAME, last_ui)
            if safe_waitkey(headless, 1) == ord('q'):
                break

        # Consuma eventuale richiesta upload già pronta
        req = cycle_state.consume_upload_request()
        if req is not None:
            try:
                expo, gain = fmt_expo_gain(cam, args)
                upload_pair_to_s3(
                    s3=s3,
                    args=args,
                    raw_img=req["raw_img"],
                    labeled_img=req["labeled_img"],
                    expo=expo,
                    gain=gain,
                    fps_real=fps_real,
                    infer_ms=req["infer_ms"],
                )
            except (BotoCoreError, ClientError, Exception) as e:
                print(f"[{PREFIX}] S3 upload error: {e}", file=sys.stderr)

    # Piccolo drain post finestra per finire quello che è già stato messo in coda
    drain_t0 = time.time()
    while (time.time() - drain_t0) < args.post_process_s:
        req = cycle_state.consume_upload_request()
        if req is not None:
            try:
                expo, gain = fmt_expo_gain(cam, args)
                summ = cycle_state.summary()
                upload_pair_to_s3(
                    s3=s3,
                    args=args,
                    raw_img=req["raw_img"],
                    labeled_img=req["labeled_img"],
                    expo=expo,
                    gain=gain,
                    fps_real=0.0,
                    infer_ms=req["infer_ms"],
                )
            except (BotoCoreError, ClientError, Exception) as e:
                print(f"[{PREFIX}] S3 upload error: {e}", file=sys.stderr)

        if task_q.unfinished_tasks == 0:
            break
        time.sleep(0.01)

    # Stop workers
    for _ in workers:
        try:
            task_q.put_nowait(None)
        except queue.Full:
            # se piena, aspetta un attimo e riprova
            time.sleep(0.05)
            task_q.put(None)

    for w in workers:
        w.join(timeout=1.0)

    summ = cycle_state.summary()
    print(
        f"[{PREFIX}] RUN stats: "
        f"produced={produced}, processed={summ['processed']}, "
        f"avg_infer_ms={summ['avg_infer_ms']}, min={summ['min_infer_ms']}, max={summ['max_infer_ms']}, "
        f"found_defect={summ['found_defect']}",
        file=sys.stderr
    )

    return summ


def main():
    args = parse_args()

    if not (0.0 <= args.crop_x0 < args.crop_x1 <= 1.0):
        raise ValueError("crop-x0/x1 non validi")
    if not (0.0 <= args.crop_y0 < args.crop_y1 <= 1.0):
        raise ValueError("crop-y0/y1 non validi")

    ok_classes = [s.strip().lower() for s in args.ok_classes.split(",")] if args.ok_classes else []
    s3 = boto3.client("s3", region_name="eu-north-1")

    print(
        f"[{PREFIX}] headless={args.headless} "
        f"queue_size={args.queue_size} num_workers={args.num_workers} "
        f"infer_max_w={args.infer_max_w} "
        f"crop=({args.crop_x0:.2f},{args.crop_y0:.2f},{args.crop_x1:.2f},{args.crop_y1:.2f}) "
        f"duration={args.duration:.2f}s post_process_s={args.post_process_s:.2f}s",
        file=sys.stderr
    )

    try:
        period_us = 1e6 / float(args.fps)
        if args.exposure_us > period_us:
            print(
                f"[WARN] Exposure ({args.exposure_us} µs) > frame period ~{int(period_us)} µs @ {args.fps:.1f} FPS.",
                file=sys.stderr,
            )
    except Exception:
        pass

    MvCamera.MV_CC_Initialize()
    cam = None
    grabber = None
    stop_evt = threading.Event()
    shared = SharedFrameBuffer()

    try:
        cam = hik_open_by_index(
            args.cam_index,
            fps=args.fps,
            exposure_us=args.exposure_us,
            gain_val=args.gain,
        )

        grabber = FrameGrabber(cam=cam, shared=shared, stop_evt=stop_evt, timeout_ms=800)
        grabber.start()

        if not args.headless:
            cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN_NAME, 1280, 800)

        if not args.daemon:
            summ = run_cycle(args, cam, shared, s3, ok_classes, args.headless)
            if args.save_last and summ["last_view"] is not None:
                try:
                    cv2.imwrite(args.save_last, summ["last_view"])
                except Exception as e:
                    print(f"[{PREFIX}] save_last error: {e}", file=sys.stderr)

            print("LIP_NOK" if summ["found_defect"] else "LIP_OK")
            sys.exit(0)

        print(
            f"[{PREFIX}] DAEMON mode. Trigger='{args.trigger_file}' Result='{args.result_file}'",
            file=sys.stderr
        )

        idle_fps = FPSMeter(window=30)
        idle_t0 = time.time()

        while True:
            frame, frame_id, _ = shared.snapshot()
            if frame is not None and not args.headless:
                fps_real = idle_fps.tick()
                roi, _ = crop_roi_normalized(frame, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
                view, _ = resize_keep_aspect(roi, args.infer_max_w)
                expo, gain = fmt_expo_gain(cam, args)
                draw_hud(
                    view,
                    [
                        f"IDLE runtime={time.time()-idle_t0:5.2f}s fps={fps_real:5.1f}",
                        f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
                        f"model={args.model}",
                        f"crop=({args.crop_x0:.2f},{args.crop_y0:.2f},{args.crop_x1:.2f},{args.crop_y1:.2f})",
                    ],
                )
                safe_imshow(args.headless, WIN_NAME, view)

            if os.path.exists(args.trigger_file):
                try:
                    os.remove(args.trigger_file)
                except Exception:
                    pass

                summ = run_cycle(args, cam, shared, s3, ok_classes, args.headless)

                token = "LIP_NOK" if summ["found_defect"] else "LIP_OK"
                print(token)
                try:
                    with open(args.result_file, "w") as f:
                        f.write(token + "\n")
                except Exception as e:
                    print(f"[{PREFIX}] write result-file error: {e}", file=sys.stderr)

                idle_t0 = time.time()
                idle_fps = FPSMeter(window=30)

            if not args.headless and safe_waitkey(args.headless, 1) == ord('q'):
                break

            if args.headless:
                time.sleep(args.idle_sleep_s)

    finally:
        stop_evt.set()
        if grabber is not None:
            grabber.join(timeout=1.0)

        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        if cam is not None:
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