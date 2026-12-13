# -*- coding: utf-8 -*-
"""
Inspection stations: one thread per camera.

A station waits for a trigger, inspects as many fresh frames as it can during its
window and answers before a hard deadline:

    NOK            a defect was confirmed on at least one frame
    OK             at least `min_frames` frames were inspected and none had a defect
    ERR_CAMERA     no frame arrived from the camera during the window
    ERR_INFER      frames arrived but none could be inspected (inference failing/too slow)
    ERR_NOT_READY  camera not open or models not loaded

OK is only ever reported for frames that were really inspected: a dead camera or a
failing model gives an error, never OK.

Decision rules are those of the v1 clients:
    detect       body / body_cl: defect = prediction with conf >= threshold whose class is
                 not in ok_classes (the logo).
    lip_cascade  crop ROI -> detection -> top-K candidates -> 224x224 patch -> classifier;
                 defect = at least one patch classified NOK with conf >= cla_nok_th.
"""
import collections
import logging
import os
import threading
import time

import cv2

from . import protocol as P
from .camera import make_camera
from .models import InferenceError, build

log = logging.getLogger("big400.station")

_models = {}
_models_lock = threading.Lock()


def get_model(name, cfg):
    """Models are shared between stations and loaded once."""
    with _models_lock:
        if name not in _models:
            t = time.monotonic()
            m = build(name, cfg)
            m.warmup()
            log.info("model %s loaded and warm in %.1fs (%s)", name, time.monotonic() - t, cfg["models"][name]["backend"])
            _models[name] = m
        return _models[name]


def resize_keep_aspect(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    s = max_w / float(w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def crop_roi_normalized(img, roi):
    x0, y0, x1, y1 = roi
    h, w = img.shape[:2]
    xx0 = int(max(0, min(w - 1, round(x0 * w))))
    yy0 = int(max(0, min(h - 1, round(y0 * h))))
    xx1 = int(max(xx0 + 1, min(w, round(x1 * w))))
    yy1 = int(max(yy0 + 1, min(h, round(y1 * h))))
    return img[yy0:yy1, xx0:xx1]


def crop_patch_with_margin(img, det, margin):
    h, w = img.shape[:2]
    mx, my = det["width"] * margin, det["height"] * margin
    x0 = int(max(0, min(w - 1, round(det["x"] - det["width"] / 2 - mx))))
    y0 = int(max(0, min(h - 1, round(det["y"] - det["height"] / 2 - my))))
    x1 = int(max(x0 + 1, min(w, round(det["x"] + det["width"] / 2 + mx))))
    y1 = int(max(y0 + 1, min(h, round(det["y"] + det["height"] / 2 + my))))
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


class _Incomplete(Exception):
    """The deadline arrived before the frame could be fully inspected."""


class Station(threading.Thread):
    SHOT_TIMEOUT_S = 2.0  # manual single frames: time allowed to get the frame from the camera
    SAFETY = 1.3          # a new frame starts only if 1.3 x its expected duration fits before the deadline

    def __init__(self, name, cfg, uploader, on_result, recorder=None):
        super().__init__(name=f"st-{name}", daemon=True)
        self.sname = name
        self.cfg = cfg
        self.scfg = cfg["stations"][name]
        self.uploader = uploader
        self.on_result = on_result
        self.recorder = recorder
        self._snap_req = collections.deque()
        self.window_s = float(self.scfg["window_s"])
        self.min_frames = int(self.scfg["min_frames"])
        self.early_exit = bool(self.scfg["early_exit_on_nok"])
        # a bottle is NOK only when the defect shows in at least this many frames of the turn (1 = any frame)
        self.min_defect_frames = max(1, int(self.scfg.get("min_defect_frames") or 1))
        # frame queue: while the bottle turns (capture_start_s..capture_stop_s after the trigger) every camera frame
        # is kept and inspected in order, also after the bottle has stopped; 0/0 = inspect the newest frame only
        self.cap_start_s = float(self.scfg.get("capture_start_s") or 0.0)
        self.cap_stop_s = float(self.scfg.get("capture_stop_s") or 0.0)
        self.cap_max = max(1, int(self.scfg.get("capture_max_frames") or 60))
        self.cap_every = max(1, int(self.scfg.get("capture_every") or 1))    # keep one camera frame in N (GPU budget)
        self.max_w = int(self.scfg["infer_max_w"])
        self.roi = self.scfg.get("roi")
        self.cam = make_camera(self.scfg["camera"])
        self.detector = None
        self.state = "INIT"
        self.detail = "starting"
        self.last = {}
        self._trig = None
        self._trig_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._est = 0.3            # expected seconds per frame, updated from measurements
        fps = float(self.cfg["preview"].get("live_fps") or 0) if self.cfg["preview"]["enabled"] else 0.0
        self.live_dt = 1.0 / fps if fps > 0 else None      # production view of the console: frames during the cycle
        self._live_t = 0.0
        self._bad_grabs = 0
        self.alive_t = time.monotonic()

    # ------------------------------------------------------------------ external API
    @property
    def ready(self):
        return self.state in ("READY", "RUNNING")

    def trigger(self, cycle, mode="plc", rec=None, record=False, window_s=None, shots=None):
        """Called from the IPC thread. mode "plc": a cycle started by the orchestrator;
        "manual": a window started from the console (no early exit, no S3, never interrupts the PLC);
        with shots=N it stops after N inspected frames (one frame = exactly the work of one frame of a PLC cycle)."""
        tag = {"mode": mode, "rec": rec}
        if not self.ready:
            self._report(cycle, P.S_ERR_NOT_READY, 0, 0.0, f"{self.state}: {self.detail}", tag)
            return
        if mode != "plc" and (self.state == "RUNNING" or self._trig is not None):
            self.on_result({"type": "result", "cycle": cycle, "station": self.sname, "status": P.S_BUSY,
                            "frames": 0, "elapsed_ms": 0.0, "note": "a cycle is running", **tag})
            return
        self._trig = {"cycle": cycle, "t0": time.monotonic(), "wall0": time.time(), "mode": mode,
                      "rec": rec, "record": bool(record and self.recorder), "window_s": window_s,
                      "shots": max(0, int(shots or 0)) if mode != "plc" else 0}
        self._trig_evt.set()

    def request_snapshot(self, req):
        """Console: one frame to a file, served by the station thread between cycles."""
        if len(self._snap_req) < 4:
            self._snap_req.append(req)

    def stop(self):
        self._stop_evt.set()
        self._trig_evt.set()

    def snapshot(self):
        return {"ready": self.ready, "state": self.state, "detail": self.detail,
                "est_frame_ms": round(self._est * 1000, 1), "last": self.last}

    # ------------------------------------------------------------------ helpers
    def _set_state(self, state, detail=""):
        if (state, detail) != (self.state, self.detail):
            log.info("[%s] %s%s", self.sname, state, f" - {detail}" if detail else "")
        self.state, self.detail = state, detail

    def _report(self, cycle, status, frames, elapsed, note="", extra=None):
        msg = {"type": "result", "cycle": cycle, "station": self.sname, "status": status,
               "frames": frames, "elapsed_ms": round(elapsed * 1000, 1), "note": note}
        if extra:
            msg.update(extra)
        self.last = {k: v for k, v in msg.items() if k != "type"}
        self.on_result(msg)

    def _load_models(self):
        self.detector = get_model(self.scfg["detector"], self.cfg)

    def _prepare(self):
        """Open the camera, load the models and measure the real time per frame."""
        self._set_state("INIT", "loading models")
        self._load_models()
        self._set_state("INIT", "opening camera")
        if not self.cam.is_open:
            self.cam.open()
        frame = None
        for _ in range(20):
            frame = self.cam.grab(500)
            if frame is not None:
                break
        if frame is None:
            raise RuntimeError("camera open but no frames")
        times = []
        for _ in range(3):
            t = time.monotonic()
            try:
                self.inspect(frame[0], time.monotonic() + 60.0)
            except _Incomplete:
                pass
            times.append(time.monotonic() - t)
        self._est = max(0.005, min(times))
        self._bad_grabs = 0
        self._set_state("READY", f"camera {self.cam.info} frame~{self._est * 1000:.0f}ms")

    # ------------------------------------------------------------------ thread
    def run(self):
        while not self._stop_evt.is_set():
            self.alive_t = time.monotonic()
            if not self.ready:
                try:
                    self._prepare()
                except Exception as e:
                    self._set_state("ERROR", f"{type(e).__name__}: {str(e)[:200]}")
                    try:
                        self.cam.close()
                    except Exception:
                        pass
                    self._stop_evt.wait(3.0)
                    continue
            if not self._wait_trigger():
                continue
            self._trig_evt.clear()
            trig, self._trig = self._trig, None
            if trig is not None and not self._stop_evt.is_set():
                self._run_window(trig)
        self.cam.close()

    def _wait_trigger(self):
        """Up to 1 s waiting for a trigger; snapshot requests are served meanwhile, then the idle camera check."""
        t_end = time.monotonic() + 1.0
        while not self._trig_evt.wait(0.05):
            if self._snap_req:
                self._serve_snapshot(self._snap_req.popleft())
            elif time.monotonic() >= t_end:
                self._idle_check()
                return False
        return True

    def _work(self, img):
        """The image the models see: ROI crop, at most infer_max_w wide."""
        return resize_keep_aspect(crop_roi_normalized(img, self.roi) if self.roi else img, self.max_w)

    def _serve_snapshot(self, req):
        out = {"type": "snapshot", "req": req.get("req"), "station": self.sname, "ok": False}
        try:
            fr = self.cam.grab(500)
            if fr is None:
                out["note"] = "no frame from the camera"
            else:
                work, path = self._work(fr[0]), req["path"]
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path))
                if req.get("save"):
                    cv2.imwrite(tmp, work, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                    if req.get("full"):
                        cv2.imwrite(path[:-4] + "_full.png", fr[0], [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                else:
                    cv2.imwrite(tmp, resize_keep_aspect(work, int(req.get("max_w", 900))), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                os.replace(tmp, path)
                out.update(ok=True, path=path, width=int(work.shape[1]), height=int(work.shape[0]))
                self._bad_grabs = 0
        except Exception as e:
            out["note"] = f"{type(e).__name__}: {str(e)[:120]}"
        self.on_result(out)

    def _idle_check(self):
        """Once per second while idle: is the camera still delivering frames?"""
        if self.cam.grab(300) is None:
            self._bad_grabs += 1
            if self._bad_grabs >= 3:
                self._set_state("ERROR", "camera stopped delivering frames")
                self.cam.close()
        else:
            self._bad_grabs = 0

    def _run_window(self, trig):
        cycle, t0, wall0, mode = trig["cycle"], trig["t0"], trig["wall0"], trig["mode"]
        manual = mode != "plc"
        window_s = min(10.0, max(0.2, float(trig["window_s"]))) if (manual and trig.get("window_s")) else self.window_s
        shots = trig.get("shots", 0)
        if shots:
            window_s = self.SHOT_TIMEOUT_S         # only the time allowed to get the frames
        early_exit = self.early_exit and not manual
        keep = [] if trig["record"] else None
        keep_max = self.recorder.max_frames if keep is not None else 0
        every = 1 if (keep is None or manual) else max(1, int(self.recorder.every.get(self.sname, 1)))
        self.state = "RUNNING"
        deadline = t0 + window_s
        grabbed = frames = errors = n_defect = 0
        need = 1 if (manual or shots) else self.min_defect_frames      # a single frame taken by hand decides alone
        found = None
        last = None
        err_note = ""
        frame_ms = []
        buffered = not manual and not shots and self.cap_stop_s > self.cap_start_s
        queue, cap_stop, cap_done = collections.deque(), threading.Event(), threading.Event()
        captured = [0, 0]                           # frames kept, frames lost because the queue was full
        seen = [0]

        def capture():
            """Camera thread of this cycle: every frame exposed while the bottle turns goes to the queue."""
            t_stop = min(t0 + self.cap_stop_s, deadline)
            try:
                while not cap_stop.is_set() and time.monotonic() < t_stop:
                    fr_ = self.cam.grab(min(200.0, max(1.0, (t_stop - time.monotonic()) * 1000.0)))
                    if fr_ is None:
                        continue
                    t_arr = time.monotonic()
                    rel = (fr_[1] - wall0) if (fr_[1] and abs(fr_[1] - wall0) < 30.0) else (t_arr - t0)
                    if rel < self.cap_start_s:
                        continue
                    if rel > self.cap_stop_s:
                        break
                    seen[0] += 1
                    if (seen[0] - 1) % self.cap_every:
                        continue
                    if len(queue) >= self.cap_max:
                        captured[1] += 1
                        continue
                    queue.append((self._work(fr_[0]), t0 + rel))
                    captured[0] += 1
            finally:
                cap_done.set()

        cap_thread = threading.Thread(target=capture, name=f"{self.sname}-capture", daemon=True) if buffered else None
        if cap_thread:
            cap_thread.start()
        while True:
            now = time.monotonic()
            if self._trig_evt.is_set():           # a newer trigger arrived: this cycle is obsolete
                cap_stop.set()
                if cap_thread:
                    cap_thread.join(0.5)
                log.warning("[%s] cycle %s superseded by a new trigger", self.sname, cycle)
                if manual:
                    self.on_result({"type": "result", "cycle": cycle, "station": self.sname, "status": P.S_BUSY,
                                    "frames": 0, "elapsed_ms": 0.0, "note": "interrupted by a PLC cycle",
                                    "mode": mode, "rec": trig["rec"]})
                self.state = "READY"
                return
            if now + self._est * self.SAFETY > deadline:
                break
            if buffered:
                if queue:
                    work_q, t_shot = queue.popleft()
                elif cap_done.is_set():
                    break                          # every frame of the turn has been inspected: answer now
                else:
                    time.sleep(0.002)
                    continue
            else:
                fr = self.cam.grab(min(200.0, max(1.0, (deadline - now) * 1000.0)))
                if fr is None:
                    continue
                img, ts = fr
                if ts and abs(ts - wall0) < 30.0 and ts < wall0 - 0.002:
                    continue                       # exposed before the trigger: not this bottle
            grabbed += 1
            t_f = time.monotonic()
            if not buffered:
                t_shot = t_f
            try:
                res = self.inspect_work(work_q, deadline) if buffered else self.inspect(img, deadline)
            except _Incomplete:
                break
            except InferenceError as e:
                errors += 1
                err_note = str(e)[:160]
                continue
            dt = time.monotonic() - t_f
            frame_ms.append(dt * 1000.0)
            self._est = 0.7 * self._est + 0.3 * dt if dt < self._est else dt
            frames += 1
            last = res
            if self.live_dt and (res["defect"] or t_f - self._live_t >= self.live_dt):
                self._live_t = t_f
                self.uploader.submit_live(self.sname, res["work"], self._live_boxes(res))
            if keep is not None and len(keep) < keep_max and (res["defect"] or (frames - 1) % every == 0):
                keep.append((res["work"], dict(self._frame_summary(res), t_ms=round((t_shot - t0) * 1000.0, 1),
                                               infer_ms=round(dt * 1000.0, 1))))
            if res["defect"]:
                n_defect += 1
                found = found or res
                if early_exit and n_defect >= need:
                    break
            if shots and frames >= shots:
                break
        elapsed = time.monotonic() - t0
        cap_stop.set()
        if cap_thread:
            cap_thread.join(0.5)                   # the camera is read by one thread at a time
        not_inspected = len(queue) + captured[1]    # frames of the turn that did not fit in the window
        if n_defect < need:
            found = None                           # seen in too few frames: not a defect of the bottle

        if found is not None:
            status = P.S_NOK
        elif frames >= (min(self.min_frames, shots) if shots else self.min_frames):
            status = P.S_OK
        elif grabbed == 0:
            status = P.S_ERR_CAMERA
        else:
            status = P.S_ERR_INFER
        note = err_note if status not in (P.S_OK, P.S_NOK) else ""
        avg = sum(frame_ms) / len(frame_ms) if frame_ms else 0.0
        self._report(cycle, status, frames, elapsed, note,
                     {"grabbed": grabbed, "infer_errors": errors, "frame_ms": round(avg, 1), "mode": mode, "rec": trig["rec"]})
        log.info("[%s] cycle %s -> %s in %.0f ms: %d frames inspected (%.0f ms/frame), %d inference errors%s%s",
                 self.sname, cycle, status, elapsed * 1000, frames, avg, errors, f" [{note}]" if note else "",
                 f", queue: {captured[0]} frames of the turn, {not_inspected} not inspected" if buffered else "")

        # after the answer: images for S3 / preview (handed to the uploader thread)
        shown = found or last
        if shown is not None:
            hud = self._hud(status, elapsed, frames, avg)
            if not manual and ((found is not None and self.scfg["save_on_defect"]) or self.scfg["force_upload"]):
                self.uploader.submit_defect(self._upload_job(shown, hud))
            self.uploader.submit_preview(self.sname, shown["work"], shown["preds"], shown["th"],
                                         self.scfg.get("ok_classes", ()), hud)
            if self.live_dt:                       # the frame that stays on the production view until the next bottle
                self.uploader.submit_live(self.sname, shown["work"], self._live_boxes(shown))
        if keep:
            self.recorder.submit({
                "rec": trig["rec"], "station": self.sname, "frames": keep, "annotate": manual,
                "th": shown["th"] if shown else 0.0, "ok_classes": list(self.scfg.get("ok_classes", ())),
                "meta": {"cycle": cycle, "mode": mode, "station": self.sname, "t": round(wall0, 3), "status": status,
                         "frames_inspected": frames, "elapsed_ms": round(elapsed * 1000.0, 1), "window_s": window_s, "shots": shots, "record_every": every,
                         "capture": {"start_s": self.cap_start_s, "stop_s": self.cap_stop_s, "every": self.cap_every, "frames": captured[0],
                                     "not_inspected": not_inspected} if buffered else None,
                         "camera": self.cam.info, "params": self._params()}})
        if grabbed == 0:
            self._set_state("ERROR", "no frames during the window")
            self.cam.close()
        else:
            self.state = "READY"

    def _hud(self, status, elapsed, frames, avg):
        info = self.cam.info
        return [f"{self.sname.upper()} {status}  window={elapsed:4.2f}s  frames={frames}  {avg:.0f} ms/frame",
                f"EXP={info.get('exposure_us')}us  GAIN={info.get('gain')}  fps={info.get('fps_resulting')}"] + self._hud_models()

    # ------------------------------------------------------------------ to implement
    def inspect(self, img, deadline):
        return self.inspect_work(self._work(img), deadline)

    def inspect_work(self, work, deadline):
        """Verdict on one image already cropped for the models (see _work)."""
        raise NotImplementedError

    def _live_boxes(self, res):
        """Boxes of the production view for one inspected frame (see uploader.render_live)."""
        return []

    def _hud_models(self):
        return []

    def _upload_job(self, res, hud):
        raise NotImplementedError

    def _frame_summary(self, res):
        """What is stored for each recorded frame (JSON): predictions and the defects found."""
        raise NotImplementedError

    def _params(self):
        """Models and thresholds in use, stored with each recorded cycle."""
        return {}


def _slim(p):
    return {"x": round(p["x"], 1), "y": round(p["y"], 1), "width": round(p["width"], 1), "height": round(p["height"], 1),
            "confidence": round(p["confidence"], 4), "class": str(p["class"])}


class DetectStation(Station):
    """Body / body_cl: one detector, defect = class outside the white list above threshold."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.th = float(self.scfg["threshold"])
        self.ok_classes = {c.strip().lower() for c in self.scfg.get("ok_classes", [])}
        # threshold of one class when it differs from `threshold` (e.g. dirt the washer removes: high; objects: strict)
        self.class_th = {str(c).strip().lower(): float(v) for c, v in (self.scfg.get("class_thresholds") or {}).items()}

    def _is_defect(self, p):
        cls = str(p["class"]).strip().lower()
        return cls not in self.ok_classes and p["confidence"] >= self.class_th.get(cls, self.th)

    def inspect_work(self, work, deadline):
        preds = self.detector.detect(work, timeout_s=deadline - time.monotonic() + 0.2)
        return {"defect": any(self._is_defect(p) for p in preds), "work": work, "preds": preds, "th": self.th}

    def _live_boxes(self, res):
        return [dict(_slim(p), defect=True, text=f"{p['class']} {p['confidence']:.2f}")
                for p in res["preds"] if self._is_defect(p)]

    def _frame_summary(self, res):
        return {"defect": res["defect"], "preds": [_slim(p) for p in res["preds"]],
                "defects": [{"class": str(p["class"]), "confidence": round(p["confidence"], 4)}
                            for p in res["preds"] if self._is_defect(p)]}

    def _params(self):
        return {"type": "detect", "detector": self.cfg["models"][self.scfg["detector"]].get("model_id", self.scfg["detector"]),
                "threshold": self.th, "class_thresholds": dict(self.class_th), "ok_classes": sorted(self.ok_classes),
                "min_defect_frames": self.min_defect_frames}

    def _hud_models(self):
        return [f"model={self.scfg['detector']}  TH={self.th:.2f}"]

    def _upload_job(self, res, hud):
        info = self.cam.info
        return {"station": self.sname, "work": res["work"], "preds": res["preds"], "th": self.th,
                "ok_classes": self.scfg.get("ok_classes", ()), "hud": hud,
                "tags": {"model": self.cfg["models"][self.scfg["detector"]].get("model_id", self.scfg["detector"]),
                         "th": f"{self.th:.2f}", "expo_us": str(info.get("exposure_us")), "gain": str(info.get("gain"))}}


class LipCascadeStation(Station):
    """Lip: detection proposes candidates, the patch classifier confirms."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        s = self.scfg
        self.det_th = float(s.get("det_th", 0.03))
        self.cla_nok_th = float(s.get("cla_nok_th", 0.5))
        self.top_k = max(1, int(s.get("top_k", 3)))
        self.margin = float(s.get("patch_margin", 0.35))
        self.patch_size = int(s.get("patch_size", 224))
        self.classifier = None
        self._est_cla = 0.1

    def _load_models(self):
        super()._load_models()
        self.classifier = get_model(self.scfg["classifier"], self.cfg)
        import numpy as np
        t = time.monotonic()
        self.classifier.classify(np.zeros((self.patch_size, self.patch_size), np.uint8), timeout_s=60.0)
        self._est_cla = time.monotonic() - t

    def inspect_work(self, work, deadline):
        preds = self.detector.detect(work, timeout_s=deadline - time.monotonic() + 0.2)
        cands = [p for p in preds if p["confidence"] >= self.det_th][:self.top_k]
        nok, seen = [], []
        for i, det in enumerate(cands):
            if time.monotonic() + self._est_cla * self.SAFETY > deadline:
                raise _Incomplete()
            patch, bbox = crop_patch_with_margin(work, det, self.margin)
            if patch.size == 0:
                continue
            patch = cv2.resize(patch, (self.patch_size, self.patch_size), interpolation=cv2.INTER_AREA)
            t = time.monotonic()
            label, conf = self.classifier.classify(patch, timeout_s=deadline - t + 0.2)
            dt = time.monotonic() - t
            self._est_cla = 0.7 * self._est_cla + 0.3 * dt if dt < self._est_cla else dt
            is_nok = label == "NOK" and conf >= self.cla_nok_th
            seen.append({"rank": i, "bbox": list(bbox), "det": _slim(det), "label": label, "conf": round(conf, 4), "nok": is_nok})
            if is_nok:
                nok.append({"det": det, "bbox": bbox, "patch": patch, "label": label, "conf": conf, "rank": i})
        return {"defect": bool(nok), "work": work, "preds": preds, "th": self.det_th, "nok": nok, "n_cand": len(cands),
                "cands": seen}

    def _live_boxes(self, res):                    # red: crack for the classifier; yellow: looked at, judged fine
        return [dict(c["det"], defect=c["nok"], text=f"crack {c['conf']:.2f}" if c["nok"] else "") for c in res["cands"]]

    def _frame_summary(self, res):
        return {"defect": res["defect"], "preds": [_slim(p) for p in res["preds"]], "cands": res["cands"],
                "defects": [{"class": c["det"]["class"], "confidence": c["det"]["confidence"], "cla_conf": c["conf"]}
                            for c in res["cands"] if c["nok"]]}

    def _params(self):
        m = self.cfg["models"]
        return {"type": "lip_cascade", "detector": m[self.scfg["detector"]].get("model_id", self.scfg["detector"]),
                "classifier": m[self.scfg["classifier"]].get("model_id", self.scfg["classifier"]),
                "engine_confidence": m[self.scfg["detector"]].get("confidence"), "det_th": self.det_th,
                "cla_nok_th": self.cla_nok_th, "top_k": self.top_k, "min_defect_frames": self.min_defect_frames,
                "patch_margin": self.margin,
                "patch_size": self.patch_size, "roi": self.roi, "infer_max_w": self.max_w}

    def _hud_models(self):
        return [f"det={self.scfg['detector']}  cla={self.scfg['classifier']}",
                f"det_th={self.det_th:.3f}  cla_nok_th={self.cla_nok_th:.3f}  top_k={self.top_k}"]

    def _upload_job(self, res, hud):
        info = self.cam.info
        m = self.cfg["models"]
        patches = [{"img": r["patch"],
                    "name": f"k{r['rank']}_det{r['det']['confidence']:.3f}_cla{r['conf']:.3f}_{r['label']}",
                    "tags": {"type": "patch", "rank": str(r["rank"]), "class": str(r["det"]["class"]),
                             "detconf": f"{r['det']['confidence']:.4f}", "clalbl": r["label"], "claconf": f"{r['conf']:.4f}"}}
                   for r in res.get("nok", [])]
        return {"station": self.sname, "work": res["work"], "preds": res["preds"], "th": self.det_th,
                "ok_classes": (), "hud": hud, "patches": patches,
                "tags": {"det_model": m[self.scfg["detector"]].get("model_id", self.scfg["detector"]),
                         "cla_model": m[self.scfg["classifier"]].get("model_id", self.scfg["classifier"]),
                         "det_th": f"{self.det_th:.3f}", "cla_nok_th": f"{self.cla_nok_th:.3f}",
                         "expo_us": str(info.get("exposure_us")), "gain": str(info.get("gain")),
                         "num_nok": str(len(patches))}}


def make_station(name, cfg, uploader, on_result, recorder=None):
    kind = cfg["stations"][name]["type"]
    return (LipCascadeStation if kind == "lip_cascade" else DetectStation)(name, cfg, uploader, on_result, recorder)
