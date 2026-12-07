# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# import os
# import sys
# import time
# import threading
# import queue
# from ctypes import *
# from typing import List, Optional, Deque, Tuple, Dict
# import argparse
# import numpy as np
# import cv2
# from collections import deque
# import uuid
# from datetime import datetime, timezone

# import boto3
# from botocore.exceptions import BotoCoreError, ClientError

# sys.path.append("/opt/MVS/Samples/aarch64/Python/MvImport")
# from MvCameraControl_class import *

# from inference_sdk import InferenceHTTPClient


# # =========================
# # DEFAULTS
# # =========================
# DEFAULT_API_URL = "http://localhost:9001"
# DEFAULT_API_KEY = "EC9puzE6crcRm7buAF1S"
# DEFAULT_DET_MODEL_ID = "big400-lip-insp-before-cleaning-da2vm/31"

# DEFAULT_TH = 0.03
# DEFAULT_TOPK = 3
# DEFAULT_PATCH_MARGIN = 0.35
# DEFAULT_PATCH_SIZE = 224

# DURATION_S = 3.0
# DEFAULT_POST_PROCESS_S = 0.2

# DEFAULT_FPS = 25.0
# DEFAULT_EXPO_US = 10000.0
# DEFAULT_GAIN = 0.0

# DEFAULT_INFER_MAX_W = 896
# DEFAULT_QUEUE_SIZE = 16
# DEFAULT_NUM_WORKERS = 2
# DEFAULT_IDLE_SLEEP_S = 0.002

# DEFAULT_CROP_X0 = 0.00
# DEFAULT_CROP_Y0 = 0.04
# DEFAULT_CROP_X1 = 0.46
# DEFAULT_CROP_Y1 = 0.98

# DEFAULT_BUCKET = "bewtr-bottle-defect-validation"
# DEFAULT_SITE = "nice"
# DEFAULT_STATION = "lip"

# WIN_NAME = "Lip Cascade - Detection Harvest"
# PIXEL_MONO8 = 0x01080001
# PREFIX = "lip_client_cascade"


# # =========================
# # UTILS
# # =========================
# def clamp(v, vmin, vmax):
#     return max(vmin, min(v, vmax))


# def normalize_conf(c):
#     try:
#         conf = float(c)
#     except Exception:
#         return 0.0
#     return conf / 100.0 if conf > 1.0 else conf


# def resize_keep_aspect(img, max_w):
#     h, w = img.shape[:2]
#     if max_w <= 0 or w <= max_w:
#         return img, 1.0
#     scale = max_w / float(w)
#     out = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
#     return out, scale


# def crop_roi_normalized(img, x0, y0, x1, y1):
#     h, w = img.shape[:2]
#     xx0 = int(clamp(round(x0 * w), 0, w - 1))
#     yy0 = int(clamp(round(y0 * h), 0, h - 1))
#     xx1 = int(clamp(round(x1 * w), xx0 + 1, w))
#     yy1 = int(clamp(round(y1 * h), yy0 + 1, h))
#     return img[yy0:yy1, xx0:xx1].copy(), (xx0, yy0, xx1, yy1)


# def frame_to_bgr(stOutFrame):
#     info = stOutFrame.stFrameInfo
#     w, h = info.nWidth, info.nHeight
#     pt = info.enPixelType
#     buf = string_at(stOutFrame.pBufAddr, info.nFrameLen)
#     if pt == PIXEL_MONO8:
#         img = np.frombuffer(buf, dtype=np.uint8, count=w * h).reshape(h, w)
#         return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#     raise RuntimeError(f"PixelType non gestito: 0x{pt:x}")


# def utc_now_str():
#     return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# def safe_imshow(headless: bool, win: str, img: np.ndarray):
#     if not headless:
#         cv2.imshow(win, img)


# def safe_waitkey(headless: bool, delay_ms: int = 1) -> int:
#     if headless:
#         return -1
#     return cv2.waitKey(delay_ms) & 0xFF


# def s3_put_jpg(s3_client, bucket: str, key: str, bgr_img: np.ndarray, extra_tags: Optional[dict] = None):
#     ok, enc = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
#     if not ok:
#         raise RuntimeError("cv2.imencode(.jpg) failed")
#     body = enc.tobytes()

#     tag_str = None
#     if extra_tags:
#         def esc(x): return str(x).replace(" ", "_")
#         tag_str = "&".join([f"{esc(k)}={esc(v)}" for k, v in extra_tags.items()])

#     kwargs = {
#         "Bucket": bucket,
#         "Key": key,
#         "Body": body,
#         "ContentType": "image/jpeg",
#     }
#     if tag_str:
#         kwargs["Tagging"] = tag_str

#     s3_client.put_object(**kwargs)


# # =========================
# # DRAW / HUD
# # =========================
# class FPSMeter:
#     def __init__(self, window: int = 30):
#         self.ts: Deque[float] = deque(maxlen=max(5, int(window)))

#     def tick(self) -> float:
#         now = time.time()
#         self.ts.append(now)
#         if len(self.ts) < 2:
#             return 0.0
#         dt = self.ts[-1] - self.ts[0]
#         if dt <= 1e-9:
#             return 0.0
#         return (len(self.ts) - 1) / dt


# def draw_hud(img, lines: List[str], origin=(12, 18), line_h=22,
#              font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.55, thickness=1):
#     if not lines:
#         return
#     x, y = origin
#     max_w = 0
#     for t in lines:
#         (tw, _), _ = cv2.getTextSize(t, font, scale, thickness)
#         max_w = max(max_w, tw)

#     box_w = max_w + 16
#     box_h = len(lines) * line_h + 12

#     overlay = img.copy()
#     cv2.rectangle(overlay, (x - 6, y - 14), (x - 6 + box_w, y - 14 + box_h), (0, 0, 0), -1)
#     cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

#     yy = y
#     for t in lines:
#         cv2.putText(img, t, (x, yy), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
#         yy += line_h


# def draw_predictions_red(img, preds, th: float):
#     if not preds or "predictions" not in preds:
#         return img

#     out = img.copy()
#     h, w = out.shape[:2]

#     for p in preds["predictions"]:
#         conf = normalize_conf(p.get("confidence", 0.0))
#         if conf < th:
#             continue

#         x = p.get("x")
#         y = p.get("y")
#         ww = p.get("width")
#         hh = p.get("height")
#         cls = p.get("class", "defect")

#         if None in (x, y, ww, hh):
#             continue

#         x_min = int(x - ww / 2)
#         y_min = int(y - hh / 2)
#         x_max = int(x + ww / 2)
#         y_max = int(y + hh / 2)

#         x_min = clamp(x_min, 0, w - 1)
#         y_min = clamp(y_min, 0, h - 1)
#         x_max = clamp(x_max, 0, w - 1)
#         y_max = clamp(y_max, 0, h - 1)

#         color = (0, 0, 255)
#         cv2.rectangle(out, (x_min, y_min), (x_max, y_max), color, 2)
#         cv2.putText(
#             out,
#             f"{cls} {conf:.2f}",
#             (x_min, max(0, y_min - 8)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.5,
#             color,
#             1,
#             cv2.LINE_AA,
#         )

#     return out


# # =========================
# # DETECTION HELPERS
# # =========================
# def extract_candidates(preds, th: float):
#     if not preds or "predictions" not in preds:
#         return []

#     out = []
#     for p in preds["predictions"]:
#         conf = normalize_conf(p.get("confidence", 0.0))
#         if conf < th:
#             continue

#         x = p.get("x")
#         y = p.get("y")
#         ww = p.get("width")
#         hh = p.get("height")
#         cls = p.get("class", "defect")

#         if None in (x, y, ww, hh):
#             continue

#         out.append({
#             "confidence": conf,
#             "class": cls,
#             "x": float(x),
#             "y": float(y),
#             "width": float(ww),
#             "height": float(hh),
#         })

#     out.sort(key=lambda d: d["confidence"], reverse=True)
#     return out


# def crop_patch_with_margin(img, det, margin_ratio: float):
#     h, w = img.shape[:2]

#     x = det["x"]
#     y = det["y"]
#     bw = det["width"]
#     bh = det["height"]

#     mx = bw * margin_ratio
#     my = bh * margin_ratio

#     x_min = int(round(x - bw / 2 - mx))
#     y_min = int(round(y - bh / 2 - my))
#     x_max = int(round(x + bw / 2 + mx))
#     y_max = int(round(y + bh / 2 + my))

#     x_min = clamp(x_min, 0, w - 1)
#     y_min = clamp(y_min, 0, h - 1)
#     x_max = clamp(x_max, x_min + 1, w)
#     y_max = clamp(y_max, y_min + 1, h)

#     patch = img[y_min:y_max, x_min:x_max].copy()
#     return patch, (x_min, y_min, x_max, y_max)


# def standardize_patch(patch: np.ndarray, patch_size: int):
#     return cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)


# # =========================
# # HIK CAMERA
# # =========================
# def set_exposure_us(cam, us):
#     try:
#         cam.MV_CC_SetEnumValue("ExposureAuto", 0)
#     except Exception:
#         pass
#     cam.MV_CC_SetFloatValue("ExposureTime", float(us))


# def get_exposure_us(cam):
#     try:
#         val = MVCC_FLOATVALUE()
#         memset(byref(val), 0, sizeof(MVCC_FLOATVALUE))
#         if cam.MV_CC_GetFloatValue("ExposureTime", val) == 0:
#             return val.fCurValue
#     except Exception:
#         pass
#     return None


# def set_gain(cam, gain_val):
#     try:
#         cam.MV_CC_SetEnumValue("GainAuto", 0)
#     except Exception:
#         pass
#     cam.MV_CC_SetFloatValue("Gain", float(gain_val))


# def get_gain(cam):
#     try:
#         val = MVCC_FLOATVALUE()
#         memset(byref(val), 0, sizeof(MVCC_FLOATVALUE))
#         if cam.MV_CC_GetFloatValue("Gain", val) == 0:
#             return val.fCurValue
#     except Exception:
#         pass
#     return None


# def fmt_expo_gain(cam, args):
#     expo_now = get_exposure_us(cam)
#     gain_now = get_gain(cam)
#     expo = int(expo_now) if expo_now is not None else int(args.exposure_us)
#     gain = float(gain_now) if gain_now is not None else float(args.gain)
#     return expo, gain


# def hik_open_by_index(idx: int, fps: float, exposure_us: float, gain_val: float):
#     deviceList = MV_CC_DEVICE_INFO_LIST()
#     ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, deviceList)
#     if ret != 0 or deviceList.nDeviceNum == 0:
#         raise RuntimeError(f"Enum devices fail or no device! ret=0x{ret:x}")
#     if idx >= deviceList.nDeviceNum:
#         raise RuntimeError(f"Device index {idx} out of range (found {deviceList.nDeviceNum})")

#     cam = MvCamera()
#     stDeviceList = cast(deviceList.pDeviceInfo[idx], POINTER(MV_CC_DEVICE_INFO)).contents
#     if cam.MV_CC_CreateHandle(stDeviceList) != 0:
#         raise RuntimeError("Create handle fail")
#     if cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0) != 0:
#         raise RuntimeError("Open device fail")

#     cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
#     cam.MV_CC_SetEnumValue("PixelFormat", PIXEL_MONO8)

#     try:
#         cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
#         cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(fps))
#     except Exception:
#         pass

#     set_exposure_us(cam, exposure_us)
#     set_gain(cam, gain_val)

#     if cam.MV_CC_StartGrabbing() != 0:
#         cam.MV_CC_CloseDevice()
#         cam.MV_CC_DestroyHandle()
#         raise RuntimeError("Start grabbing fail")
#     return cam


# def hik_grab_one(cam, timeout_ms=800):
#     stOutFrame = MV_FRAME_OUT()
#     memset(byref(stOutFrame), 0, sizeof(stOutFrame))
#     ret = cam.MV_CC_GetImageBuffer(stOutFrame, timeout_ms)
#     if ret != 0:
#         return None
#     try:
#         return frame_to_bgr(stOutFrame)
#     finally:
#         cam.MV_CC_FreeImageBuffer(stOutFrame)


# def hik_close(cam):
#     try:
#         cam.MV_CC_StopGrabbing()
#     except Exception:
#         pass
#     try:
#         cam.MV_CC_CloseDevice()
#     except Exception:
#         pass
#     try:
#         cam.MV_CC_DestroyHandle()
#     except Exception:
#         pass


# # =========================
# # ARGPARSE
# # =========================
# def parse_args():
#     ap = argparse.ArgumentParser()

#     ap.add_argument("--cam-index", type=int, default=2)

#     ap.add_argument("--api-url", default=os.getenv("RF_API_URL", DEFAULT_API_URL))
#     ap.add_argument("--api-key", default=os.getenv("RF_API_KEY", DEFAULT_API_KEY))
#     ap.add_argument("--det-model", default=os.getenv("RF_DET_MODEL_ID", DEFAULT_DET_MODEL_ID))

#     ap.add_argument("--th", type=float, default=DEFAULT_TH)
#     ap.add_argument("--top-k", type=int, default=DEFAULT_TOPK)
#     ap.add_argument("--patch-margin", type=float, default=DEFAULT_PATCH_MARGIN)
#     ap.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)

#     ap.add_argument("--duration", type=float, default=DURATION_S)
#     ap.add_argument("--post-process-s", type=float, default=DEFAULT_POST_PROCESS_S)

#     ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
#     ap.add_argument("--exposure-us", type=float, default=DEFAULT_EXPO_US)
#     ap.add_argument("--gain", type=float, default=DEFAULT_GAIN)

#     ap.add_argument("--daemon", action="store_true")
#     ap.add_argument("--trigger-file", default="/tmp/lip_go")
#     ap.add_argument("--result-file", default="/tmp/lip_res")
#     ap.add_argument("--headless", action="store_true")

#     ap.add_argument("--bucket", default=os.getenv("AWS_S3_BUCKET", DEFAULT_BUCKET))
#     ap.add_argument("--site", default=os.getenv("PLANT_SITE", DEFAULT_SITE))
#     ap.add_argument("--station", default=os.getenv("CAM_STATION", DEFAULT_STATION))

#     ap.add_argument("--save-candidates", action="store_true", default=False)
#     ap.add_argument("--max-saved-per-cycle", type=int, default=20)
#     ap.add_argument("--save-raw-roi", action="store_true", default=False)

#     ap.add_argument("--infer-max-w", type=int, default=DEFAULT_INFER_MAX_W)
#     ap.add_argument("--queue-size", type=int, default=DEFAULT_QUEUE_SIZE)
#     ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
#     ap.add_argument("--idle-sleep-s", type=float, default=DEFAULT_IDLE_SLEEP_S)

#     ap.add_argument("--crop-x0", type=float, default=DEFAULT_CROP_X0)
#     ap.add_argument("--crop-y0", type=float, default=DEFAULT_CROP_Y0)
#     ap.add_argument("--crop-x1", type=float, default=DEFAULT_CROP_X1)
#     ap.add_argument("--crop-y1", type=float, default=DEFAULT_CROP_Y1)

#     return ap.parse_args()


# # =========================
# # MULTITHREAD BUFFER
# # =========================
# class SharedFrameBuffer:
#     def __init__(self):
#         self.lock = threading.Lock()
#         self.frame: Optional[np.ndarray] = None
#         self.frame_id: int = 0
#         self.ts: float = 0.0

#     def update(self, frame: np.ndarray):
#         with self.lock:
#             self.frame = frame
#             self.frame_id += 1
#             self.ts = time.time()

#     def snapshot(self):
#         with self.lock:
#             if self.frame is None:
#                 return None, 0, 0.0
#             return self.frame.copy(), self.frame_id, self.ts


# class FrameGrabber(threading.Thread):
#     def __init__(self, cam, shared: SharedFrameBuffer, stop_evt: threading.Event, timeout_ms=800):
#         super().__init__(daemon=True)
#         self.cam = cam
#         self.shared = shared
#         self.stop_evt = stop_evt
#         self.timeout_ms = timeout_ms

#     def run(self):
#         while not self.stop_evt.is_set():
#             img = hik_grab_one(self.cam, timeout_ms=self.timeout_ms)
#             if img is None:
#                 continue
#             self.shared.update(img)


# class CycleState:
#     def __init__(self):
#         self.lock = threading.Lock()
#         self.found_defect = False
#         self.processed = 0
#         self.saved_count = 0
#         self.infer_ms_values: List[float] = []
#         self.last_view: Optional[np.ndarray] = None

#     def set_defect(self):
#         with self.lock:
#             self.found_defect = True

#     def add_processed(self, infer_ms: float, view_img: np.ndarray):
#         with self.lock:
#             self.processed += 1
#             self.infer_ms_values.append(float(infer_ms))
#             self.last_view = view_img.copy()

#     def can_save_more(self, max_saved_per_cycle: int):
#         with self.lock:
#             return self.saved_count < max_saved_per_cycle

#     def mark_saved(self):
#         with self.lock:
#             self.saved_count += 1

#     def summary(self):
#         with self.lock:
#             vals = list(self.infer_ms_values)
#             return {
#                 "found_defect": self.found_defect,
#                 "processed": self.processed,
#                 "saved_count": self.saved_count,
#                 "avg_infer_ms": (sum(vals) / len(vals)) if vals else None,
#                 "min_infer_ms": min(vals) if vals else None,
#                 "max_infer_ms": max(vals) if vals else None,
#                 "last_view": None if self.last_view is None else self.last_view.copy(),
#             }


# # =========================
# # SAVE PATCHES TO S3
# # =========================
# def save_candidate_patch(
#     s3,
#     args,
#     cycle_state: CycleState,
#     patch_img: np.ndarray,
#     roi_annotated: np.ndarray,
#     roi_raw: np.ndarray,
#     conf: float,
#     frame_id: int,
#     cand_idx: int,
#     bbox_xyxy: Tuple[int, int, int, int],
# ):
#     if not cycle_state.can_save_more(args.max_saved_per_cycle):
#         return

#     ts = utc_now_str()
#     ev = uuid.uuid4().hex[:10]

#     tags = {
#         "site": args.site,
#         "station": args.station,
#         "det_model": args.det_model,
#         "conf": f"{conf:.4f}",
#         "frame_id": str(frame_id),
#         "cand_idx": str(cand_idx),
#         "bbox": f"{bbox_xyxy[0]}_{bbox_xyxy[1]}_{bbox_xyxy[2]}_{bbox_xyxy[3]}",
#     }

#     if args.save_candidates:
#         patch_key = f"{args.site}/{args.station}/patch/{ts}_{ev}_f{frame_id:06d}_k{cand_idx}_c{conf:.3f}.jpg"
#         s3_put_jpg(s3, args.bucket, patch_key, patch_img, extra_tags=tags)

#         ann_key = f"{args.site}/{args.station}/annotated/{ts}_{ev}_f{frame_id:06d}.jpg"
#         s3_put_jpg(s3, args.bucket, ann_key, roi_annotated, extra_tags=tags)

#         if args.save_raw_roi:
#             raw_key = f"{args.site}/{args.station}/raw/{ts}_{ev}_f{frame_id:06d}.jpg"
#             s3_put_jpg(s3, args.bucket, raw_key, roi_raw, extra_tags=tags)

#     cycle_state.mark_saved()


# # =========================
# # WORKER
# # =========================
# class InferenceWorker(threading.Thread):
#     def __init__(self, worker_id, task_q, cycle_state, args, s3):
#         super().__init__(daemon=True)
#         self.worker_id = worker_id
#         self.task_q = task_q
#         self.cycle_state = cycle_state
#         self.args = args
#         self.s3 = s3
#         self.client = InferenceHTTPClient(api_url=args.api_url, api_key=args.api_key)
#         self.stop_evt = threading.Event()

#     def run(self):
#         while not self.stop_evt.is_set():
#             try:
#                 item = self.task_q.get(timeout=0.1)
#             except queue.Empty:
#                 continue

#             if item is None:
#                 self.task_q.task_done()
#                 break

#             frame_id = item["frame_id"]
#             roi_img = item["roi_img"]

#             preds = None
#             infer_ms = 0.0

#             try:
#                 t0 = time.perf_counter()
#                 preds = self.client.infer(roi_img, model_id=self.args.det_model)
#                 infer_ms = (time.perf_counter() - t0) * 1000.0
#             except Exception as e:
#                 print(f"[{PREFIX}] worker {self.worker_id} inference error: {e}", file=sys.stderr)

#             roi_annotated = draw_predictions_red(roi_img, preds, self.args.th)
#             candidates = extract_candidates(preds, self.args.th)

#             if len(candidates) > 0:
#                 self.cycle_state.set_defect()

#             topk = candidates[:max(1, self.args.top_k)]

#             for cand_idx, det in enumerate(topk):
#                 patch_raw, patch_bbox = crop_patch_with_margin(
#                     roi_img,
#                     det,
#                     margin_ratio=self.args.patch_margin
#                 )
#                 patch_std = standardize_patch(patch_raw, self.args.patch_size)

#                 try:
#                     save_candidate_patch(
#                         s3=self.s3,
#                         args=self.args,
#                         cycle_state=self.cycle_state,
#                         patch_img=patch_std,
#                         roi_annotated=roi_annotated,
#                         roi_raw=roi_img,
#                         conf=det["confidence"],
#                         frame_id=frame_id,
#                         cand_idx=cand_idx,
#                         bbox_xyxy=patch_bbox,
#                     )
#                 except Exception as e:
#                     print(f"[{PREFIX}] save candidate error: {e}", file=sys.stderr)

#             self.cycle_state.add_processed(infer_ms, roi_annotated)
#             self.task_q.task_done()


# # =========================
# # RUN CYCLE
# # =========================
# def hud_lines(mode: str, run_s: float, fps_real: float, expo: int, gain: float, args, avg_infer_ms, qsize, processed, saved_count):
#     return [
#         f"{mode} runtime={run_s:5.2f}s fps={fps_real:5.1f} q={qsize} proc={processed} saved={saved_count}",
#         f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
#         f"det_model={args.det_model}",
#         f"TH={args.th:.2f} topK={args.top_k} patch={args.patch_size}",
#         f"infer_ms(avg)={avg_infer_ms:.1f}" if avg_infer_ms is not None else "infer_ms(avg)=--",
#     ]


# def run_cycle(args, cam, shared: SharedFrameBuffer, s3, headless: bool):
#     task_q = queue.Queue(maxsize=max(1, args.queue_size))
#     cycle_state = CycleState()

#     workers = [
#         InferenceWorker(
#             worker_id=i,
#             task_q=task_q,
#             cycle_state=cycle_state,
#             args=args,
#             s3=s3,
#         )
#         for i in range(max(1, args.num_workers))
#     ]
#     for w in workers:
#         w.start()

#     fpsm = FPSMeter(window=30)
#     t0 = time.time()
#     produced = 0
#     last_seen_frame_id = -1

#     while (time.time() - t0) < args.duration:
#         frame, frame_id, _ts = shared.snapshot()
#         if frame is None:
#             time.sleep(args.idle_sleep_s)
#             continue

#         if frame_id == last_seen_frame_id:
#             time.sleep(args.idle_sleep_s)
#             continue

#         last_seen_frame_id = frame_id
#         fps_real = fpsm.tick()

#         roi, _ = crop_roi_normalized(frame, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
#         roi_resized, _ = resize_keep_aspect(roi, args.infer_max_w)

#         payload = {
#             "frame_id": frame_id,
#             "roi_img": roi_resized,
#         }

#         try:
#             task_q.put_nowait(payload)
#             produced += 1
#         except queue.Full:
#             pass

#         if not headless:
#             expo, gain = fmt_expo_gain(cam, args)
#             summ = cycle_state.summary()

#             display_img = summ["last_view"] if summ["last_view"] is not None else roi_resized.copy()
#             draw_hud(
#                 display_img,
#                 hud_lines(
#                     "RUN",
#                     time.time() - t0,
#                     fps_real,
#                     expo,
#                     gain,
#                     args,
#                     summ["avg_infer_ms"],
#                     task_q.qsize(),
#                     summ["processed"],
#                     summ["saved_count"],
#                 ),
#             )
#             safe_imshow(headless, WIN_NAME, display_img)
#             if safe_waitkey(headless, 1) == ord('q'):
#                 break

#     drain_t0 = time.time()
#     while (time.time() - drain_t0) < args.post_process_s:
#         if task_q.unfinished_tasks == 0:
#             break
#         time.sleep(0.01)

#     for _ in workers:
#         try:
#             task_q.put_nowait(None)
#         except queue.Full:
#             time.sleep(0.05)
#             task_q.put(None)

#     for w in workers:
#         w.join(timeout=1.0)

#     summ = cycle_state.summary()
#     print(
#         f"[{PREFIX}] RUN stats: "
#         f"produced={produced}, processed={summ['processed']}, saved={summ['saved_count']}, "
#         f"avg_infer_ms={summ['avg_infer_ms']}, min={summ['min_infer_ms']}, max={summ['max_infer_ms']}, "
#         f"found_defect={summ['found_defect']}",
#         file=sys.stderr
#     )
#     return summ


# # =========================
# # MAIN
# # =========================
# def main():
#     args = parse_args()

#     if not (0.0 <= args.crop_x0 < args.crop_x1 <= 1.0):
#         raise ValueError("crop-x0/x1 non validi")
#     if not (0.0 <= args.crop_y0 < args.crop_y1 <= 1.0):
#         raise ValueError("crop-y0/y1 non validi")

#     s3 = boto3.client("s3", region_name="eu-north-1")

#     print(
#         f"[{PREFIX}] headless={args.headless} "
#         f"queue_size={args.queue_size} num_workers={args.num_workers} "
#         f"infer_max_w={args.infer_max_w} "
#         f"crop=({args.crop_x0:.2f},{args.crop_y0:.2f},{args.crop_x1:.2f},{args.crop_y1:.2f}) "
#         f"det_model={args.det_model} th={args.th:.3f} top_k={args.top_k} "
#         f"patch_margin={args.patch_margin:.2f} patch_size={args.patch_size}",
#         file=sys.stderr
#     )

#     MvCamera.MV_CC_Initialize()
#     cam = None
#     grabber = None
#     stop_evt = threading.Event()
#     shared = SharedFrameBuffer()

#     try:
#         cam = hik_open_by_index(
#             args.cam_index,
#             fps=args.fps,
#             exposure_us=args.exposure_us,
#             gain_val=args.gain,
#         )

#         grabber = FrameGrabber(cam=cam, shared=shared, stop_evt=stop_evt, timeout_ms=800)
#         grabber.start()

#         if not args.headless:
#             cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
#             cv2.resizeWindow(WIN_NAME, 1280, 800)

#         if not args.daemon:
#             summ = run_cycle(args, cam, shared, s3, args.headless)
#             print("LIP_NOK" if summ["found_defect"] else "LIP_OK")
#             sys.exit(0)

#         print(f"[{PREFIX}] DAEMON mode. Trigger='{args.trigger_file}' Result='{args.result_file}'", file=sys.stderr)

#         idle_fps = FPSMeter(window=30)
#         idle_t0 = time.time()

#         while True:
#             frame, _frame_id, _ = shared.snapshot()
#             if frame is not None and not args.headless:
#                 fps_real = idle_fps.tick()
#                 roi, _ = crop_roi_normalized(frame, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
#                 view, _ = resize_keep_aspect(roi, args.infer_max_w)
#                 expo, gain = fmt_expo_gain(cam, args)
#                 draw_hud(
#                     view,
#                     [
#                         f"IDLE runtime={time.time()-idle_t0:5.2f}s fps={fps_real:5.1f}",
#                         f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
#                         f"det_model={args.det_model}",
#                         f"TH={args.th:.2f} topK={args.top_k}",
#                         f"patch={args.patch_size} margin={args.patch_margin:.2f}",
#                     ],
#                 )
#                 safe_imshow(args.headless, WIN_NAME, view)

#             if os.path.exists(args.trigger_file):
#                 try:
#                     os.remove(args.trigger_file)
#                 except Exception:
#                     pass

#                 summ = run_cycle(args, cam, shared, s3, args.headless)

#                 token = "LIP_NOK" if summ["found_defect"] else "LIP_OK"
#                 print(token)
#                 try:
#                     with open(args.result_file, "w") as f:
#                         f.write(token + "\n")
#                 except Exception as e:
#                     print(f"[{PREFIX}] write result-file error: {e}", file=sys.stderr)

#                 idle_t0 = time.time()
#                 idle_fps = FPSMeter(window=30)

#             if not args.headless and safe_waitkey(args.headless, 1) == ord('q'):
#                 break

#             if args.headless:
#                 time.sleep(args.idle_sleep_s)

#     finally:
#         stop_evt.set()
#         if grabber is not None:
#             grabber.join(timeout=1.0)

#         if not args.headless:
#             try:
#                 cv2.destroyAllWindows()
#             except Exception:
#                 pass

#         if cam is not None:
#             try:
#                 hik_close(cam)
#             except Exception:
#                 pass

#         try:
#             MvCamera.MV_CC_Finalize()
#         except Exception:
#             pass


# if __name__ == "__main__":
#     main()




#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import threading
import queue
from ctypes import *
from typing import List, Optional, Deque, Tuple
import argparse
import numpy as np
import cv2
from collections import deque
import uuid
from datetime import datetime, timezone

import boto3

sys.path.append("/opt/MVS/Samples/aarch64/Python/MvImport")
from MvCameraControl_class import *

from inference_sdk import InferenceHTTPClient


# =========================
# DEFAULTS
# =========================
DEFAULT_API_URL = "http://localhost:9001"
DEFAULT_API_KEY = "EC9puzE6crcRm7buAF1S"
DEFAULT_DET_MODEL_ID = "big400-lip-insp-before-cleaning-da2vm/31"

DEFAULT_TH = 0.03
DEFAULT_TOPK = 3
DEFAULT_PATCH_MARGIN = 0.35
DEFAULT_PATCH_SIZE = 224

DURATION_S = 3.0
DEFAULT_POST_PROCESS_S = 0.2

DEFAULT_FPS = 25.0
DEFAULT_EXPO_US = 10000.0
DEFAULT_GAIN = 0.0

DEFAULT_INFER_MAX_W = 896
DEFAULT_QUEUE_SIZE = 16
DEFAULT_NUM_WORKERS = 2
DEFAULT_IDLE_SLEEP_S = 0.002

DEFAULT_CROP_X0 = 0.00
DEFAULT_CROP_Y0 = 0.04
DEFAULT_CROP_X1 = 0.46
DEFAULT_CROP_Y1 = 0.98

# fixed patches inside ROI (normalized wrt ROI)
DEFAULT_FIXED_REGION_X0 = 0.10
DEFAULT_FIXED_REGION_Y0 = 0.08
DEFAULT_FIXED_REGION_X1 = 0.55
DEFAULT_FIXED_REGION_Y1 = 0.92
DEFAULT_FIXED_COLS = 2
DEFAULT_FIXED_ROWS = 4
DEFAULT_FIXED_ROW_SHIFT = 1   # <-- sposta giù di 1 patch
DEFAULT_MAX_FIXED_SAVED_PER_CYCLE = 40

DEFAULT_BUCKET = "bewtr-bottle-defect-validation"
DEFAULT_SITE = "nice"
DEFAULT_STATION = "lip"

WIN_NAME = "Lip Cascade - Detection Harvest"
PIXEL_MONO8 = 0x01080001
PREFIX = "lip_client_cascade"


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


def resize_keep_aspect(img, max_w):
    h, w = img.shape[:2]
    if max_w <= 0 or w <= max_w:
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


def frame_to_bgr(stOutFrame):
    info = stOutFrame.stFrameInfo
    w, h = info.nWidth, info.nHeight
    pt = info.enPixelType
    buf = string_at(stOutFrame.pBufAddr, info.nFrameLen)
    if pt == PIXEL_MONO8:
        img = np.frombuffer(buf, dtype=np.uint8, count=w * h).reshape(h, w)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise RuntimeError(f"PixelType non gestito: 0x{pt:x}")


def utc_now_str():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def safe_imshow(headless: bool, win: str, img: np.ndarray):
    if not headless:
        cv2.imshow(win, img)


def safe_waitkey(headless: bool, delay_ms: int = 1) -> int:
    if headless:
        return -1
    return cv2.waitKey(delay_ms) & 0xFF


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


def draw_fixed_patch_grid(img, boxes_xyxy):
    out = img.copy()
    for idx, (x0, y0, x1, y1) in enumerate(boxes_xyxy):
        color = (0, 255, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        cv2.putText(
            out,
            f"F{idx}",
            (x0, max(0, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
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


def crop_patch_with_margin(img, det, margin_ratio: float):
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


def standardize_patch(patch: np.ndarray, patch_size: int):
    return cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)


def generate_fixed_patch_boxes(
    roi_img: np.ndarray,
    region_x0: float,
    region_y0: float,
    region_x1: float,
    region_y1: float,
    rows: int,
    cols: int,
    row_shift: int = 0,
):
    h, w = roi_img.shape[:2]

    rx0 = int(clamp(round(region_x0 * w), 0, w - 1))
    ry0 = int(clamp(round(region_y0 * h), 0, h - 1))
    rx1 = int(clamp(round(region_x1 * w), rx0 + 1, w))
    ry1 = int(clamp(round(region_y1 * h), ry0 + 1, h))

    region_w = rx1 - rx0
    region_h = ry1 - ry0

    cols = max(1, cols)
    rows = max(1, rows)

    patch_side = int(min(region_w / cols, region_h / rows))
    patch_side = max(8, patch_side)

    shift_px = int(row_shift * patch_side)

    boxes = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(rx0 + c * patch_side)
            y0 = int(ry0 + r * patch_side + shift_px)
            x1 = int(min(x0 + patch_side, w))
            y1 = int(min(y0 + patch_side, h))

            # se esce sotto, la ignoriamo
            if y0 >= h:
                continue
            if (x1 - x0) < 4 or (y1 - y0) < 4:
                continue

            boxes.append((x0, y0, x1, y1))
    return boxes


# =========================
# HIK CAMERA
# =========================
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
        raise RuntimeError("Open device fail")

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
# ARGPARSE
# =========================
def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--cam-index", type=int, default=2)

    ap.add_argument("--api-url", default=os.getenv("RF_API_URL", DEFAULT_API_URL))
    ap.add_argument("--api-key", default=os.getenv("RF_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--det-model", default=os.getenv("RF_DET_MODEL_ID", DEFAULT_DET_MODEL_ID))

    ap.add_argument("--th", type=float, default=DEFAULT_TH)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOPK)
    ap.add_argument("--patch-margin", type=float, default=DEFAULT_PATCH_MARGIN)
    ap.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)

    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--post-process-s", type=float, default=DEFAULT_POST_PROCESS_S)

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

    ap.add_argument("--save-candidates", action="store_true", default=False)
    ap.add_argument("--max-saved-per-cycle", type=int, default=20)
    ap.add_argument("--save-raw-roi", action="store_true", default=False)

    ap.add_argument("--save-fixed-patches", action="store_true", default=False)
    ap.add_argument("--fixed-cols", type=int, default=DEFAULT_FIXED_COLS)
    ap.add_argument("--fixed-rows", type=int, default=DEFAULT_FIXED_ROWS)
    ap.add_argument("--fixed-row-shift", type=int, default=DEFAULT_FIXED_ROW_SHIFT)
    ap.add_argument("--fixed-region-x0", type=float, default=DEFAULT_FIXED_REGION_X0)
    ap.add_argument("--fixed-region-y0", type=float, default=DEFAULT_FIXED_REGION_Y0)
    ap.add_argument("--fixed-region-x1", type=float, default=DEFAULT_FIXED_REGION_X1)
    ap.add_argument("--fixed-region-y1", type=float, default=DEFAULT_FIXED_REGION_Y1)
    ap.add_argument("--max-fixed-saved-per-cycle", type=int, default=DEFAULT_MAX_FIXED_SAVED_PER_CYCLE)

    ap.add_argument("--infer-max-w", type=int, default=DEFAULT_INFER_MAX_W)
    ap.add_argument("--queue-size", type=int, default=DEFAULT_QUEUE_SIZE)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--idle-sleep-s", type=float, default=DEFAULT_IDLE_SLEEP_S)

    ap.add_argument("--crop-x0", type=float, default=DEFAULT_CROP_X0)
    ap.add_argument("--crop-y0", type=float, default=DEFAULT_CROP_Y0)
    ap.add_argument("--crop-x1", type=float, default=DEFAULT_CROP_X1)
    ap.add_argument("--crop-y1", type=float, default=DEFAULT_CROP_Y1)

    return ap.parse_args()


# =========================
# MULTITHREAD BUFFER
# =========================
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

    def run(self):
        while not self.stop_evt.is_set():
            img = hik_grab_one(self.cam, timeout_ms=self.timeout_ms)
            if img is None:
                continue
            self.shared.update(img)


class CycleState:
    def __init__(self):
        self.lock = threading.Lock()
        self.found_defect = False
        self.processed = 0
        self.saved_count = 0
        self.fixed_saved_count = 0
        self.infer_ms_values: List[float] = []
        self.last_view: Optional[np.ndarray] = None

    def set_defect(self):
        with self.lock:
            self.found_defect = True

    def add_processed(self, infer_ms: float, view_img: np.ndarray):
        with self.lock:
            self.processed += 1
            self.infer_ms_values.append(float(infer_ms))
            self.last_view = view_img.copy()

    def can_save_more(self, max_saved_per_cycle: int):
        with self.lock:
            return self.saved_count < max_saved_per_cycle

    def mark_saved(self):
        with self.lock:
            self.saved_count += 1

    def can_save_more_fixed(self, max_fixed_saved_per_cycle: int):
        with self.lock:
            return self.fixed_saved_count < max_fixed_saved_per_cycle

    def mark_fixed_saved(self):
        with self.lock:
            self.fixed_saved_count += 1

    def summary(self):
        with self.lock:
            vals = list(self.infer_ms_values)
            return {
                "found_defect": self.found_defect,
                "processed": self.processed,
                "saved_count": self.saved_count,
                "fixed_saved_count": self.fixed_saved_count,
                "avg_infer_ms": (sum(vals) / len(vals)) if vals else None,
                "min_infer_ms": min(vals) if vals else None,
                "max_infer_ms": max(vals) if vals else None,
                "last_view": None if self.last_view is None else self.last_view.copy(),
            }


# =========================
# SAVE TO S3
# =========================
def save_detection_candidate_patch(
    s3,
    args,
    cycle_state: CycleState,
    patch_img: np.ndarray,
    roi_annotated: np.ndarray,
    roi_raw: np.ndarray,
    conf: float,
    frame_id: int,
    cand_idx: int,
    bbox_xyxy: Tuple[int, int, int, int],
):
    if not cycle_state.can_save_more(args.max_saved_per_cycle):
        return

    ts = utc_now_str()
    ev = uuid.uuid4().hex[:10]

    tags = {
        "type": "det",
        "site": args.site,
        "station": args.station,
        "det_model": args.det_model,
        "conf": f"{conf:.4f}",
        "frame_id": str(frame_id),
        "cand_idx": str(cand_idx),
        "bbox": f"{bbox_xyxy[0]}_{bbox_xyxy[1]}_{bbox_xyxy[2]}_{bbox_xyxy[3]}",
    }

    if args.save_candidates:
        patch_key = f"{args.site}/{args.station}/patch/det_{ts}_{ev}_f{frame_id:06d}_k{cand_idx}_c{conf:.3f}.jpg"
        s3_put_jpg(s3, args.bucket, patch_key, patch_img, extra_tags=tags)

        ann_key = f"{args.site}/{args.station}/annotated/det_{ts}_{ev}_f{frame_id:06d}.jpg"
        s3_put_jpg(s3, args.bucket, ann_key, roi_annotated, extra_tags=tags)

        if args.save_raw_roi:
            raw_key = f"{args.site}/{args.station}/raw/det_{ts}_{ev}_f{frame_id:06d}.jpg"
            s3_put_jpg(s3, args.bucket, raw_key, roi_raw, extra_tags=tags)

    cycle_state.mark_saved()


def save_fixed_patch(
    s3,
    args,
    cycle_state: CycleState,
    patch_img: np.ndarray,
    roi_grid_img: np.ndarray,
    roi_raw: np.ndarray,
    frame_id: int,
    fixed_idx: int,
    bbox_xyxy: Tuple[int, int, int, int],
):
    if not cycle_state.can_save_more_fixed(args.max_fixed_saved_per_cycle):
        return

    ts = utc_now_str()
    ev = uuid.uuid4().hex[:10]

    tags = {
        "type": "fixed",
        "site": args.site,
        "station": args.station,
        "det_model": args.det_model,
        "frame_id": str(frame_id),
        "fixed_idx": str(fixed_idx),
        "bbox": f"{bbox_xyxy[0]}_{bbox_xyxy[1]}_{bbox_xyxy[2]}_{bbox_xyxy[3]}",
    }

    patch_key = f"{args.site}/{args.station}/patch/fixed_{ts}_{ev}_f{frame_id:06d}_i{fixed_idx}.jpg"
    s3_put_jpg(s3, args.bucket, patch_key, patch_img, extra_tags=tags)

    ann_key = f"{args.site}/{args.station}/annotated/fixed_{ts}_{ev}_f{frame_id:06d}.jpg"
    s3_put_jpg(s3, args.bucket, ann_key, roi_grid_img, extra_tags=tags)

    if args.save_raw_roi:
        raw_key = f"{args.site}/{args.station}/raw/fixed_{ts}_{ev}_f{frame_id:06d}.jpg"
        s3_put_jpg(s3, args.bucket, raw_key, roi_raw, extra_tags=tags)

    cycle_state.mark_fixed_saved()


# =========================
# WORKER
# =========================
class InferenceWorker(threading.Thread):
    def __init__(self, worker_id, task_q, cycle_state, args, s3):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.task_q = task_q
        self.cycle_state = cycle_state
        self.args = args
        self.s3 = s3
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

            frame_id = item["frame_id"]
            roi_img = item["roi_img"]

            preds = None
            infer_ms = 0.0

            try:
                t0 = time.perf_counter()
                preds = self.client.infer(roi_img, model_id=self.args.det_model)
                infer_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                print(f"[{PREFIX}] worker {self.worker_id} inference error: {e}", file=sys.stderr)

            roi_det_annotated = draw_predictions_red(roi_img, preds, self.args.th)
            candidates = extract_candidates(preds, self.args.th)

            if len(candidates) > 0:
                self.cycle_state.set_defect()

            topk = candidates[:max(1, self.args.top_k)]

            for cand_idx, det in enumerate(topk):
                patch_raw, patch_bbox = crop_patch_with_margin(
                    roi_img,
                    det,
                    margin_ratio=self.args.patch_margin
                )
                patch_std = standardize_patch(patch_raw, self.args.patch_size)

                try:
                    save_detection_candidate_patch(
                        s3=self.s3,
                        args=self.args,
                        cycle_state=self.cycle_state,
                        patch_img=patch_std,
                        roi_annotated=roi_det_annotated,
                        roi_raw=roi_img,
                        conf=det["confidence"],
                        frame_id=frame_id,
                        cand_idx=cand_idx,
                        bbox_xyxy=patch_bbox,
                    )
                except Exception as e:
                    print(f"[{PREFIX}] save detection candidate error: {e}", file=sys.stderr)

            final_view = roi_det_annotated

            if self.args.save_fixed_patches:
                fixed_boxes = generate_fixed_patch_boxes(
                    roi_img=roi_img,
                    region_x0=self.args.fixed_region_x0,
                    region_y0=self.args.fixed_region_y0,
                    region_x1=self.args.fixed_region_x1,
                    region_y1=self.args.fixed_region_y1,
                    rows=self.args.fixed_rows,
                    cols=self.args.fixed_cols,
                    row_shift=self.args.fixed_row_shift,
                )
                roi_grid_img = draw_fixed_patch_grid(roi_det_annotated, fixed_boxes)

                for fixed_idx, (x0, y0, x1, y1) in enumerate(fixed_boxes):
                    if not self.cycle_state.can_save_more_fixed(self.args.max_fixed_saved_per_cycle):
                        break

                    patch_raw = roi_img[y0:y1, x0:x1].copy()
                    if patch_raw.size == 0:
                        continue
                    patch_std = standardize_patch(patch_raw, self.args.patch_size)

                    try:
                        save_fixed_patch(
                            s3=self.s3,
                            args=self.args,
                            cycle_state=self.cycle_state,
                            patch_img=patch_std,
                            roi_grid_img=roi_grid_img,
                            roi_raw=roi_img,
                            frame_id=frame_id,
                            fixed_idx=fixed_idx,
                            bbox_xyxy=(x0, y0, x1, y1),
                        )
                    except Exception as e:
                        print(f"[{PREFIX}] save fixed patch error: {e}", file=sys.stderr)

                final_view = roi_grid_img

            self.cycle_state.add_processed(infer_ms, final_view)
            self.task_q.task_done()


# =========================
# RUN CYCLE
# =========================
def hud_lines(mode: str, run_s: float, fps_real: float, expo: int, gain: float, args, avg_infer_ms, qsize, processed, saved_count, fixed_saved_count):
    return [
        f"{mode} runtime={run_s:5.2f}s fps={fps_real:5.1f} q={qsize} proc={processed}",
        f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
        f"det_model={args.det_model}",
        f"TH={args.th:.2f} topK={args.top_k} patch={args.patch_size}",
        f"saved_det={saved_count} saved_fixed={fixed_saved_count}",
        f"infer_ms(avg)={avg_infer_ms:.1f}" if avg_infer_ms is not None else "infer_ms(avg)=--",
    ]


def run_cycle(args, cam, shared: SharedFrameBuffer, s3, headless: bool):
    task_q = queue.Queue(maxsize=max(1, args.queue_size))
    cycle_state = CycleState()

    workers = [
        InferenceWorker(
            worker_id=i,
            task_q=task_q,
            cycle_state=cycle_state,
            args=args,
            s3=s3,
        )
        for i in range(max(1, args.num_workers))
    ]
    for w in workers:
        w.start()

    fpsm = FPSMeter(window=30)
    t0 = time.time()
    produced = 0
    last_seen_frame_id = -1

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

        roi, _ = crop_roi_normalized(frame, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
        roi_resized, _ = resize_keep_aspect(roi, args.infer_max_w)

        payload = {
            "frame_id": frame_id,
            "roi_img": roi_resized,
        }

        try:
            task_q.put_nowait(payload)
            produced += 1
        except queue.Full:
            pass

        if not headless:
            expo, gain = fmt_expo_gain(cam, args)
            summ = cycle_state.summary()

            display_img = summ["last_view"] if summ["last_view"] is not None else roi_resized.copy()
            draw_hud(
                display_img,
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
                    summ["saved_count"],
                    summ["fixed_saved_count"],
                ),
            )
            safe_imshow(headless, WIN_NAME, display_img)
            if safe_waitkey(headless, 1) == ord('q'):
                break

    drain_t0 = time.time()
    while (time.time() - drain_t0) < args.post_process_s:
        if task_q.unfinished_tasks == 0:
            break
        time.sleep(0.01)

    for _ in workers:
        try:
            task_q.put_nowait(None)
        except queue.Full:
            time.sleep(0.05)
            task_q.put(None)

    for w in workers:
        w.join(timeout=1.0)

    summ = cycle_state.summary()
    print(
        f"[{PREFIX}] RUN stats: "
        f"produced={produced}, processed={summ['processed']}, "
        f"saved_det={summ['saved_count']}, saved_fixed={summ['fixed_saved_count']}, "
        f"avg_infer_ms={summ['avg_infer_ms']}, min={summ['min_infer_ms']}, max={summ['max_infer_ms']}, "
        f"found_defect={summ['found_defect']}",
        file=sys.stderr
    )
    return summ


# =========================
# MAIN
# =========================
def main():
    args = parse_args()

    if not (0.0 <= args.crop_x0 < args.crop_x1 <= 1.0):
        raise ValueError("crop-x0/x1 non validi")
    if not (0.0 <= args.crop_y0 < args.crop_y1 <= 1.0):
        raise ValueError("crop-y0/y1 non validi")
    if not (0.0 <= args.fixed_region_x0 < args.fixed_region_x1 <= 1.0):
        raise ValueError("fixed-region-x0/x1 non validi")
    if not (0.0 <= args.fixed_region_y0 < args.fixed_region_y1 <= 1.0):
        raise ValueError("fixed-region-y0/y1 non validi")

    s3 = boto3.client("s3", region_name="eu-north-1")

    print(
        f"[{PREFIX}] headless={args.headless} "
        f"queue_size={args.queue_size} num_workers={args.num_workers} "
        f"infer_max_w={args.infer_max_w} "
        f"crop=({args.crop_x0:.2f},{args.crop_y0:.2f},{args.crop_x1:.2f},{args.crop_y1:.2f}) "
        f"det_model={args.det_model} th={args.th:.3f} top_k={args.top_k} "
        f"patch_margin={args.patch_margin:.2f} patch_size={args.patch_size} "
        f"save_fixed_patches={args.save_fixed_patches} "
        f"fixed_region=({args.fixed_region_x0:.2f},{args.fixed_region_y0:.2f},{args.fixed_region_x1:.2f},{args.fixed_region_y1:.2f}) "
        f"fixed_grid={args.fixed_cols}x{args.fixed_rows} row_shift={args.fixed_row_shift}",
        file=sys.stderr
    )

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
            summ = run_cycle(args, cam, shared, s3, args.headless)
            print("LIP_NOK" if summ["found_defect"] else "LIP_OK")
            sys.exit(0)

        print(f"[{PREFIX}] DAEMON mode. Trigger='{args.trigger_file}' Result='{args.result_file}'", file=sys.stderr)

        idle_fps = FPSMeter(window=30)
        idle_t0 = time.time()

        while True:
            frame, _frame_id, _ = shared.snapshot()
            if frame is not None and not args.headless:
                fps_real = idle_fps.tick()
                roi, _ = crop_roi_normalized(frame, args.crop_x0, args.crop_y0, args.crop_x1, args.crop_y1)
                view, _ = resize_keep_aspect(roi, args.infer_max_w)

                if args.save_fixed_patches:
                    fixed_boxes = generate_fixed_patch_boxes(
                        roi_img=view,
                        region_x0=args.fixed_region_x0,
                        region_y0=args.fixed_region_y0,
                        region_x1=args.fixed_region_x1,
                        region_y1=args.fixed_region_y1,
                        rows=args.fixed_rows,
                        cols=args.fixed_cols,
                        row_shift=args.fixed_row_shift,
                    )
                    view = draw_fixed_patch_grid(view, fixed_boxes)

                expo, gain = fmt_expo_gain(cam, args)
                draw_hud(
                    view,
                    [
                        f"IDLE runtime={time.time()-idle_t0:5.2f}s fps={fps_real:5.1f}",
                        f"EXP={expo}us GAIN={gain:.2f} target_fps={args.fps:.1f}",
                        f"det_model={args.det_model}",
                        f"TH={args.th:.2f} topK={args.top_k}",
                        f"patch={args.patch_size} margin={args.patch_margin:.2f}",
                        f"fixed={args.save_fixed_patches} grid={args.fixed_cols}x{args.fixed_rows} shift={args.fixed_row_shift}",
                    ],
                )
                safe_imshow(args.headless, WIN_NAME, view)

            if os.path.exists(args.trigger_file):
                try:
                    os.remove(args.trigger_file)
                except Exception:
                    pass

                summ = run_cycle(args, cam, shared, s3, args.headless)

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