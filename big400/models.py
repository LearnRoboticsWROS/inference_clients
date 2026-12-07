# -*- coding: utf-8 -*-
"""
Inference backends.

Two interchangeable implementations of the same interface:

  tensorrt        TensorRT FP16 engine executed in this process (no HTTP, no JPEG, no Docker).
                  Pre/post-processing reproduce the Roboflow inference server 0.64.7 so that
                  results match the server the models were validated with.
  roboflow_http   The Roboflow inference server on localhost:9001, as in v1. Works with any
                  Roboflow model; kept as reference and fallback.

    detector.detect(img)      -> [{"x","y","width","height","confidence","class"}, ...] sorted by confidence
    classifier.classify(img)  -> (label, confidence)

`img` is uint8, grey (HxW) or BGR (HxWx3). Box coordinates refer to `img`.
"""
import base64
import ctypes
import json
import logging
import os
import queue
import threading

import cv2
import numpy as np

from . import config as cfgmod

log = logging.getLogger("big400.models")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKGROUND_CLASS = "background_class83422"


class InferenceError(RuntimeError):
    pass


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


# ====================================================================== Roboflow HTTP
class _RoboflowHttp:
    def __init__(self, name, mcfg, cfg):
        import requests
        self.name = name
        self.model_id = mcfg["model_id"]
        self.confidence = mcfg.get("confidence")
        self.url = cfg["roboflow"]["api_url"].rstrip("/")
        self.api_key = cfgmod.roboflow_api_key(cfg)
        self.session = requests.Session()
        self.requests = requests

    def _post(self, endpoint, img, timeout_s, extra):
        ok, enc = cv2.imencode(".jpg", to_bgr(img))       # same encoding as inference_sdk
        if not ok:
            raise InferenceError("jpeg encode failed")
        payload = {"model_id": self.model_id, "api_key": self.api_key,
                   "image": {"type": "base64", "value": base64.b64encode(enc.tobytes()).decode("ascii")}}
        payload.update(extra)
        try:
            r = self.session.post(self.url + endpoint, json=payload, timeout=(1.0, max(0.05, timeout_s or 10.0)))
            r.raise_for_status()
            return r.json()
        except self.requests.RequestException as e:
            raise InferenceError(f"{self.name}: {type(e).__name__}: {str(e)[:160]}") from None


class RoboflowHttpDetector(_RoboflowHttp):
    def detect(self, img, timeout_s=None):
        extra = {} if self.confidence is None else {"confidence": float(self.confidence)}
        resp = self._post("/infer/object_detection", img, timeout_s, extra)
        return sorted(resp.get("predictions", []), key=lambda p: -p["confidence"])

    def warmup(self):
        self.detect(np.zeros((64, 64), np.uint8), timeout_s=180.0)


class RoboflowHttpClassifier(_RoboflowHttp):
    def classify(self, img, timeout_s=None):
        resp = self._post("/infer/classification", img, timeout_s, {})
        return str(resp.get("top", "")).upper() or "UNKNOWN", float(resp.get("confidence", 0.0))

    def warmup(self):
        self.classify(np.zeros((64, 64), np.uint8), timeout_s=180.0)


# ====================================================================== TensorRT
class GpuExecutor(threading.Thread):
    """One thread owns the GPU: requests from the stations run one at a time, first come
    first served. Keeps latency predictable and avoids any cross-thread CUDA state."""

    def __init__(self):
        super().__init__(name="gpu", daemon=True)
        self._q = queue.Queue()
        self.start()

    def run(self):
        while True:
            fn, args, box, done = self._q.get()
            try:
                box.append((True, fn(*args)))
            except BaseException as e:      # delivered to the caller
                box.append((False, e))
            done.set()

    def call(self, fn, *args):
        box, done = [], threading.Event()
        self._q.put((fn, args, box, done))
        done.wait()
        ok, val = box[0]
        if not ok:
            raise val
        return val


_cudart = None


def _cuda():
    global _cudart
    if _cudart is None:
        last = None
        for lib in ("libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so.12", "/usr/local/cuda-12.6/lib64/libcudart.so.12"):
            try:
                _cudart = ctypes.CDLL(lib)
                break
            except OSError as e:
                last = e
        if _cudart is None:
            raise InferenceError(f"CUDA runtime not found: {last}")
        _cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        _cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _cudart.cudaFree.argtypes = [ctypes.c_void_p]
    return _cudart


class TrtEngine:
    """A deserialized engine with fixed-shape device buffers. All methods run on the GPU thread."""

    H2D, D2H = 1, 2

    def __init__(self, path, gpu):
        self.path = path
        self.gpu = gpu
        gpu.call(self._load)

    def _load(self):
        import tensorrt as trt
        cuda = _cuda()
        self._trt_logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(self._trt_logger)
        with open(self.path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise InferenceError(f"cannot load engine {self.path} (built with another TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.inputs, self.outputs, self._addr = [], [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            ptr = ctypes.c_void_p()
            if cuda.cudaMalloc(ctypes.byref(ptr), nbytes) != 0:
                raise InferenceError("cudaMalloc failed")
            self.ctx.set_tensor_address(name, ptr.value)
            self._addr.append(ptr.value)
            rec = {"name": name, "shape": shape, "dtype": dtype, "ptr": ptr, "nbytes": nbytes}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(rec)
            else:
                rec["host"] = np.empty(shape, dtype)
                self.outputs.append(rec)
        self.input_shape = self.inputs[0]["shape"]

    def _run(self, x):
        cuda = _cuda()
        inp = self.inputs[0]
        x = np.ascontiguousarray(x, dtype=inp["dtype"])
        if x.shape != inp["shape"]:
            raise InferenceError(f"input shape {x.shape} != engine {inp['shape']}")
        cuda.cudaMemcpy(inp["ptr"], x.ctypes.data_as(ctypes.c_void_p), inp["nbytes"], self.H2D)
        if not self.ctx.execute_v2(self._addr):
            raise InferenceError("TensorRT execution failed")
        out = {}
        for o in self.outputs:
            cuda.cudaMemcpy(o["host"].ctypes.data_as(ctypes.c_void_p), o["ptr"], o["nbytes"], self.D2H)
            out[o["name"]] = o["host"].astype(np.float32, copy=True)
        return out

    def infer(self, x):
        return self.gpu.call(self._run, x)


def _letterbox_dims(w, h, in_w, in_h):
    """New size and padding exactly as Roboflow's letterbox_image()."""
    ratio = w / h
    if ratio >= in_w / in_h:
        nw, nh = in_w, int(in_w / ratio)
    else:
        nh, nw = in_h, int(in_h * ratio)
    return nw, nh, (in_w - nw) // 2, (in_h - nh) // 2


class _TrtModel:
    def __init__(self, name, mcfg, cfg, gpu):
        self.name = name
        engine_path = cfgmod.resolve(mcfg["engine"])
        meta_path = os.path.splitext(engine_path)[0] + ".json"
        if not os.path.exists(engine_path) or not os.path.exists(meta_path):
            raise InferenceError(f"{name}: engine or metadata missing ({engine_path}); build it with tools/build_engine.py")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.arch = self.meta["arch"]
        self.resize = self.meta["resize"]                  # "letterbox" | "stretch"
        self.classes = list(self.meta["classes"])
        self.confidence = float(mcfg.get("confidence", 0.4))
        self.norm = mcfg.get("norm", self.meta.get("norm", "server"))
        self.engine = TrtEngine(engine_path, gpu)
        _, _, self.in_h, self.in_w = self.engine.input_shape

    def warmup(self):
        x = np.zeros(self.engine.input_shape, np.float32)
        for _ in range(3):
            self.engine.infer(x)

    @staticmethod
    def _planes(img):
        """uint8 image -> planes in B, G, R order (a single shared plane for grey images)."""
        if img.ndim == 2:
            return [img]
        return [img[:, :, 0], img[:, :, 1], img[:, :, 2]]


class TrtDetector(_TrtModel):
    """arch 'rfdetr' (outputs dets + labels) or 'yolo_e2e' (NMS-free head, output0 = [x1,y1,x2,y2,conf,cls])."""

    def __init__(self, name, mcfg, cfg, gpu):
        super().__init__(name, mcfg, cfg, gpu)
        if self.arch == "rfdetr":
            self.bg_index = self.classes.index(BACKGROUND_CLASS) if BACKGROUND_CLASS in self.classes else None
            self.class_names = [c for c in self.classes if c != BACKGROUND_CLASS]
            # The server normalises the BGR image with the RGB mean/std and swaps channels afterwards,
            # so R is normalised with the blue statistics and vice versa. 'server' reproduces that
            # (parity with what was validated in production); 'rgb' is the textbook order.
            order = (2, 1, 0) if self.norm == "server" else (0, 1, 2)
            self._mean = [IMAGENET_MEAN[i] for i in order]
            self._std = [IMAGENET_STD[i] for i in order]
        elif self.arch == "yolo_e2e":
            self.class_names = self.classes
        else:
            raise InferenceError(f"{name}: unsupported detector arch '{self.arch}'")

    def _preprocess(self, img):
        h, w = img.shape[:2]
        planes = self._planes(img)
        x = np.zeros((1, 3, self.in_h, self.in_w), np.float32)
        if self.arch == "rfdetr":
            nw, nh, px, py = _letterbox_dims(w, h, self.in_w, self.in_h)
            rs = [cv2.resize(p.astype(np.float32), (nw, nh)) * (1.0 / 255.0) for p in planes]
            for c in range(3):                           # output channel c = R, G, B
                src = rs[0] if len(rs) == 1 else rs[2 - c]
                x[0, c, py:py + nh, px:px + nw] = (src - self._mean[c]) / self._std[c]
        else:                                            # yolo: stretch, /255, RGB
            rs = [cv2.resize(p.astype(np.float32), (self.in_w, self.in_h)) * (1.0 / 255.0) for p in planes]
            for c in range(3):
                x[0, c] = rs[0] if len(rs) == 1 else rs[2 - c]
        return x

    def _post_rfdetr(self, out, w, h):
        boxes, logits = out["dets"][0], out["labels"][0]
        nq, nc = logits.shape
        z = np.exp(-np.abs(logits))
        scores = np.where(logits >= 0, 1 / (1 + z), z / (1 + z)).reshape(-1)
        k = min(300, scores.size)
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        sc = scores[idx]
        keep = sc > self.confidence
        idx, sc = idx[keep], sc[keep]
        q, lab = idx // nc, idx % nc
        if self.bg_index is not None:
            m = lab != self.bg_index
            lab = np.where(lab > self.bg_index, lab - 1, lab)
            q, lab, sc = q[m], lab[m], sc[m]
        m = lab < len(self.class_names)
        q, lab, sc = q[m], lab[m], sc[m]
        b = boxes[q]
        xyxy = np.concatenate([b[:, :2] - 0.5 * b[:, 2:], b[:, :2] + 0.5 * b[:, 2:]], axis=1)
        scale = min(self.in_w / w, self.in_h / h)
        pad_x = (self.in_w - int(w * scale)) / 2
        pad_y = (self.in_h - int(h * scale)) / 2
        xyxy = xyxy * np.array([self.in_w, self.in_h, self.in_w, self.in_h], np.float32)
        xyxy[:, [0, 2]] -= pad_x
        xyxy[:, [1, 3]] -= pad_y
        xyxy /= scale
        np.clip(xyxy, [0, 0, 0, 0], [w, h, w, h], out=xyxy)
        return xyxy, sc, lab

    def _post_yolo(self, out, w, h):
        p = out["output0"][0]
        p = p[p[:, 4] > self.confidence]
        xyxy = p[:, :4] * np.array([w / self.in_w, h / self.in_h, w / self.in_w, h / self.in_h], np.float32)
        xyxy = np.round(np.clip(xyxy, [0, 0, 0, 0], [w, h, w, h]))
        order = np.argsort(-p[:, 4])
        return xyxy[order], p[order, 4], p[order, 5].astype(int)

    def detect(self, img, timeout_s=None):
        h, w = img.shape[:2]
        out = self.engine.infer(self._preprocess(img))
        xyxy, sc, lab = (self._post_rfdetr if self.arch == "rfdetr" else self._post_yolo)(out, w, h)
        return [{"x": float((b[0] + b[2]) / 2), "y": float((b[1] + b[3]) / 2),
                 "width": float(b[2] - b[0]), "height": float(b[3] - b[1]),
                 "confidence": float(s), "class": self.class_names[int(c)], "class_id": int(c)}
                for b, s, c in zip(xyxy, sc, lab)]


class TrtClassifier(_TrtModel):
    """Single-label classifier (Roboflow ViT / DINOv3 classification export)."""

    def _preprocess(self, img):
        h, w = img.shape[:2]
        if self.resize == "letterbox":
            nw, nh, px, py = _letterbox_dims(w, h, self.in_w, self.in_h)
        else:
            nw, nh, px, py = self.in_w, self.in_h, 0, 0
        # uint8 resize of the 3-channel image, exactly as the server does. On ARM, OpenCV rounds a
        # 1-channel uint8 resize differently (+-1 grey level on ~10% of the pixels) and that is
        # enough to move the output of this classifier by several points.
        rs = cv2.resize(to_bgr(img), (nw, nh))
        x = np.empty((1, 3, self.in_h, self.in_w), np.float32)
        for c in range(3):                                        # RGB
            canvas = np.zeros((self.in_h, self.in_w), np.float32)
            canvas[py:py + nh, px:px + nw] = rs[:, :, 2 - c]
            x[0, c] = (canvas * (1.0 / 255.0) - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        return x

    def scores(self, img):
        out = self.engine.infer(self._preprocess(img))
        logits = next(iter(out.values())).reshape(-1)[:len(self.classes)]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def classify(self, img, timeout_s=None):
        p = self.scores(img)
        i = int(np.argmax(p))
        return str(self.classes[i]).upper(), round(float(p[i]), 4)


# ====================================================================== factory
_gpu = None


def build(name, cfg):
    """Create the model `name` from cfg['models'][name]."""
    global _gpu
    mcfg = cfg["models"][name]
    if mcfg["backend"] == "roboflow_http":
        return (RoboflowHttpDetector if mcfg["task"] == "detect" else RoboflowHttpClassifier)(name, mcfg, cfg)
    if _gpu is None:
        _gpu = GpuExecutor()
    return (TrtDetector if mcfg["task"] == "detect" else TrtClassifier)(name, mcfg, cfg, _gpu)
