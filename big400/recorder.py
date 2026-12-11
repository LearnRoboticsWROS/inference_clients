# -*- coding: utf-8 -*-
"""
Frames of a cycle on local disk, written after the answer has been sent.

The stations keep the inspected frames in memory during the window and hand them over
here (a queue put). A low-priority thread writes them, so the cycle is never delayed:

    <data_dir>/cycles/<YYYYMMDD>/<HHMMSS>_<c|m><cycle>/<station>/f000.png ...   lossless, as the models saw them
    <data_dir>/cycles/.../<station>/cycle.json                                  predictions of every frame
    <data_dir>/cycles/.../<station>/annotated/f000.jpg                          manual inference only

The console (big400.console) reads these folders to show, label and export the frames.
Old cycles are deleted automatically unless they hold a `.keep` file (the console marks
the cycles that belong to a validation session).
"""
import json
import logging
import os
import queue
import shutil
import threading
import time

import cv2

from . import config as cfgmod
from .models import to_bgr

log = logging.getLogger("big400.record")


def draw_frame(work, frame, th, ok_classes):
    """Annotated copy of a recorded frame: detections, and for the lip the classifier verdict."""
    out = to_bgr(work).copy()
    ok = {str(c).strip().lower() for c in ok_classes}
    cands = {c["rank"]: c for c in frame.get("cands", [])}
    for i, p in enumerate(frame.get("preds", [])):
        if p["confidence"] < th:
            continue
        x0, y0 = int(p["x"] - p["width"] / 2), int(p["y"] - p["height"] / 2)
        x1, y1 = int(p["x"] + p["width"] / 2), int(p["y"] + p["height"] / 2)
        text = f"{p['class']} {p['confidence']:.2f}"
        c = cands.get(i) if "cands" in frame else None
        if c is not None:
            color = (0, 0, 255) if c["nok"] else (0, 200, 255)
            text += f" | {c['label']} {c['conf']:.2f}"
        elif "cands" in frame:
            color = (160, 160, 160)                      # proposed by the detector, not classified
        else:
            color = (0, 255, 0) if str(p["class"]).strip().lower() in ok else (0, 0, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        cv2.putText(out, text, (max(0, x0), max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out


class Recorder(threading.Thread):
    def __init__(self, cfg, notify):
        super().__init__(name="recorder", daemon=True)
        r = cfg["record"]
        self.enabled = bool(r["enabled"])
        self.stations = set(r["stations"])
        self.root = cfgmod.resolve(cfg["data_dir"])
        self.keep_cycles = int(r["keep_cycles"])
        self.min_free = float(r["min_free_gb"]) * 1e9
        self.max_frames = int(r["max_frames"])
        self.every = dict(r.get("every") or {})      # station -> keep one frame in N of a PLC cycle
        self._notify = notify
        self._q = queue.Queue(maxsize=8)
        self._jobs = 0
        self._warned = 0.0
        self.stats = {"cycles": 0, "frames": 0, "dropped": 0}

    # ---- called from the IPC / station threads (never block) ------------------
    def new_cycle(self, cycle, mode):
        """Identifier of a cycle = its folder, relative to data_dir. Nothing is created yet."""
        t = time.localtime()
        return "cycles/%s/%s_%s%s" % (time.strftime("%Y%m%d", t), time.strftime("%H%M%S", t),
                                      "c" if mode == "plc" else "m", cycle)

    def wants(self, station, mode):
        return mode != "plc" or (self.enabled and station in self.stations)

    def submit(self, job):
        try:
            self._q.put_nowait(job)
        except queue.Full:
            self.stats["dropped"] += 1
            log.warning("recorder busy: frames of %s/%s not saved", job["rec"], job["station"])

    # ---- worker ---------------------------------------------------------------
    def run(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)     # this thread only
        except (OSError, AttributeError):
            pass
        while True:
            job = self._q.get()
            try:
                self._write(job)
            except Exception:
                log.exception("recorder error")
            self._jobs += 1
            if self._jobs % 10 == 0:
                try:
                    self._prune()
                except Exception:
                    log.exception("prune error")

    def _write(self, job):
        os.makedirs(self.root, exist_ok=True)
        if shutil.disk_usage(self.root).free < self.min_free:
            if time.monotonic() - self._warned > 60.0:
                self._warned = time.monotonic()
                log.warning("less than %.0f GB free: frames are not being recorded", self.min_free / 1e9)
            self.stats["dropped"] += 1
            return
        t = time.monotonic()
        d = os.path.join(self.root, job["rec"], job["station"])
        os.makedirs(d, exist_ok=True)
        if job["annotate"]:
            os.makedirs(os.path.join(d, "annotated"), exist_ok=True)
        frames = []
        for i, (work, summary) in enumerate(job["frames"]):
            name = f"f{i:03d}.png"
            cv2.imwrite(os.path.join(d, name), work, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if job["annotate"]:
                cv2.imwrite(os.path.join(d, "annotated", f"f{i:03d}.jpg"),
                            draw_frame(work, summary, job["th"], job["ok_classes"]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            frames.append(dict(summary, i=i, file=name))
        h, w = job["frames"][0][0].shape[:2]
        meta = dict(job["meta"], rec=job["rec"], width=int(w), height=int(h), frames=frames)
        with open(os.path.join(d, "cycle.json.tmp"), "w") as f:
            json.dump(meta, f)
        os.replace(os.path.join(d, "cycle.json.tmp"), os.path.join(d, "cycle.json"))     # last: the cycle is complete
        self.stats["cycles"] += 1
        self.stats["frames"] += len(frames)
        log.info("recorded %s/%s: %d frames in %.0f ms", job["rec"], job["station"], len(frames), (time.monotonic() - t) * 1000)
        self._notify({"type": "recorded", "rec": job["rec"], "station": job["station"], "cycle": job["meta"]["cycle"],
                      "mode": job["meta"]["mode"], "frames": len(frames)})

    def _prune(self):
        base = os.path.join(self.root, "cycles")
        if not os.path.isdir(base):
            return
        cycles = []
        for day in sorted(os.listdir(base)):
            for c in sorted(os.listdir(os.path.join(base, day))):
                p = os.path.join(base, day, c)
                if os.path.isdir(p) and not os.path.exists(os.path.join(p, ".keep")):
                    cycles.append(p)
        for p in cycles[:max(0, len(cycles) - self.keep_cycles)]:
            shutil.rmtree(p, ignore_errors=True)
