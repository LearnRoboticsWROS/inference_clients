# -*- coding: utf-8 -*-
"""
Defect image upload to S3, decoupled from the inspection cycle.

The stations only hand over the images (a queue put, microseconds). A worker thread
draws the annotations, encodes the JPEGs, writes them to a spool directory and then
uploads the spool to S3. If the network is down the files stay in the spool and are
sent later, oldest first; the inspection cycle is never delayed by the network.

S3 layout and tags are the same as in v1:
    s3://<bucket>/<site>/<station>/{raw|annotated|patch}/<UTC_TS>_<EVENT>...jpg
"""
import json
import logging
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np

from . import config as cfgmod
from .models import to_bgr

log = logging.getLogger("big400.upload")


# ------------------------------------------------------------------ drawing (same look as v1)
def draw_boxes(img, preds, th=0.0, ok_classes=()):
    h, w = img.shape[:2]
    ok = {c.strip().lower() for c in ok_classes}
    for p in preds or []:
        if p["confidence"] < th:
            continue
        x0 = int(max(0, min(w - 1, p["x"] - p["width"] / 2)))
        y0 = int(max(0, min(h - 1, p["y"] - p["height"] / 2)))
        x1 = int(max(0, min(w - 1, p["x"] + p["width"] / 2)))
        y1 = int(max(0, min(h - 1, p["y"] + p["height"] / 2)))
        color = (0, 255, 0) if str(p["class"]).lower().replace(" ", "") in ok else (0, 0, 255)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f"{p['class']} {p['confidence']:.2f}", (x0, max(0, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_hud(img, lines, origin=(12, 18), line_h=22, scale=0.55):
    if not lines:
        return
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    box_w = max(cv2.getTextSize(t, font, scale, 1)[0][0] for t in lines) + 16
    box_h = len(lines) * line_h + 12
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 6, y - 14), (x - 6 + box_w, y - 14 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + i * line_h), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(work, preds, th, ok_classes, hud):
    out = to_bgr(work).copy()
    draw_boxes(out, preds, th, ok_classes)
    draw_hud(out, hud)
    return out


LIVE_RED, LIVE_YELLOW = (60, 60, 235), (40, 200, 240)


def render_live(work, boxes, max_w):
    """Reduced picture for the production view of the console: cheap enough to be drawn during a cycle.
    boxes: x, y, width, height of the centre format in pixels of `work`, text, defect."""
    step = max(1, -(-work.shape[1] // max(1, int(max_w))))     # one pixel in `step`: no filtering, almost free
    k = 1.0 / step
    img = work if step == 1 else np.ascontiguousarray(work[::step, ::step])
    out = to_bgr(img)
    if out is work:
        out = out.copy()
    hh, ww = out.shape[:2]
    for b in boxes or []:
        x0, y0 = int((b["x"] - b["width"] / 2) * k), int((b["y"] - b["height"] / 2) * k)
        x1, y1 = int((b["x"] + b["width"] / 2) * k), int((b["y"] + b["height"] / 2) * k)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(ww - 1, x1), min(hh - 1, y1)
        color = LIVE_RED if b.get("defect") else LIVE_YELLOW
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 3 if b.get("defect") else 1)
        if b.get("text"):
            cv2.putText(out, b["text"], (x0, y0 - 8 if y0 > 24 else y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def _tag_string(tags):
    return "&".join(f"{str(k).replace(' ', '_')}={str(v).replace(' ', '_')}" for k, v in tags.items())


class Uploader(threading.Thread):
    def __init__(self, cfg):
        super().__init__(name="uploader", daemon=True)
        self.ucfg = cfg["upload"]
        self.enabled = bool(self.ucfg["enabled"])
        self.site = cfg["site"]
        self.spool = cfgmod.resolve(self.ucfg["spool_dir"])
        self.preview_dir = cfg["preview"]["dir"] if cfg["preview"]["enabled"] else None
        self._q = queue.Queue(maxsize=int(self.ucfg["queue_max"]))
        self._previews = {}
        self._wake = threading.Event()
        self.live_max_w = int(cfg["preview"].get("live_max_w") or 800)
        self._lives = {}
        self._live_wake = threading.Event()
        self._s3 = None
        self._next_retry = 0.0
        self.stats = {"queued": 0, "dropped": 0, "uploaded": 0, "failed": 0, "spooled": 0}

    # ---- called by the stations (never blocks) ----------------------------
    def submit_defect(self, job):
        """job: station, work, preds, th, ok_classes, hud, tags, patches=[{img, name, tags}]"""
        if not self.enabled:
            return
        try:
            self._q.put_nowait(job)
            self.stats["queued"] += 1
        except queue.Full:
            self.stats["dropped"] += 1
            log.warning("upload queue full: defect image dropped (%d so far)", self.stats["dropped"])
        self._wake.set()

    def submit_preview(self, station, work, preds, th, ok_classes, hud):
        if self.preview_dir:
            self._previews[station] = (work, preds, th, ok_classes, hud)
            self._wake.set()

    def submit_live(self, station, work, boxes):
        """Frame of the production view of the console: the latest one wins, the station never waits."""
        if self.preview_dir:
            self._lives[station] = (work, boxes)
            self._live_wake.set()

    # ---- worker ------------------------------------------------------------
    def _live_loop(self):
        """Own thread: the live view keeps moving while an image is being sent to S3. Low priority (on Linux a
        thread has its own nice value): the inspection always goes first."""
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
        except (OSError, AttributeError):
            pass
        while True:
            self._live_wake.wait()
            self._live_wake.clear()
            for station in list(self._lives):
                try:
                    work, boxes = self._lives.pop(station)
                    tmp = os.path.join(self.preview_dir, f".prod_{station}.jpg")
                    cv2.imwrite(tmp, render_live(work, boxes, self.live_max_w), [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    os.replace(tmp, os.path.join(self.preview_dir, f"prod_{station}.jpg"))
                except Exception:
                    log.exception("live view frame of %s", station)

    def run(self):
        os.makedirs(self.spool, exist_ok=True)
        if self.preview_dir:
            os.makedirs(self.preview_dir, exist_ok=True)
            threading.Thread(target=self._live_loop, name="live-view", daemon=True).start()
        while True:
            self._wake.wait(timeout=30.0)
            self._wake.clear()
            try:
                self._write_previews()
                while True:
                    try:
                        job = self._q.get_nowait()
                    except queue.Empty:
                        break
                    self._spool_job(job)
                if self.enabled:
                    self._flush_spool()
            except Exception:
                log.exception("uploader error")

    def _write_previews(self):
        for station in list(self._previews):
            work, preds, th, ok_classes, hud = self._previews.pop(station)
            tmp = os.path.join(self.preview_dir, f".{station}.jpg")
            cv2.imwrite(tmp, render(work, preds, th, ok_classes, hud), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            os.replace(tmp, os.path.join(self.preview_dir, f"{station}.jpg"))

    def _spool_one(self, key, bgr, tags):
        path = os.path.join(self.spool, key.replace("/", "__"))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.ucfg["jpeg_quality"])])
        if not ok:
            return
        with open(path + ".json.tmp", "w") as f:
            json.dump({"key": key, "tags": tags}, f)
        with open(path + ".tmp", "wb") as f:
            f.write(enc.tobytes())
        os.replace(path + ".json.tmp", path + ".json")
        os.replace(path + ".tmp", path)          # the .jpg appears last: a spool entry is always complete
        self.stats["spooled"] += 1

    def _spool_job(self, job):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ev = uuid.uuid4().hex[:12]
        base = f"{self.site}/{job['station']}"
        tags = {"site": self.site, "station": job["station"], **job.get("tags", {})}
        self._spool_one(f"{base}/raw/{ts}_{ev}.jpg", to_bgr(job["work"]), tags)
        self._spool_one(f"{base}/annotated/{ts}_{ev}.jpg",
                        render(job["work"], job["preds"], job["th"], job["ok_classes"], job["hud"]), tags)
        for p in job.get("patches", []):
            self._spool_one(f"{base}/patch/{ts}_{ev}_{p['name']}.jpg", to_bgr(p["img"]),
                            {"site": self.site, "station": job["station"], **p["tags"]})
        self._trim_spool()

    def _trim_spool(self):
        limit = float(self.ucfg["spool_max_mb"]) * 1e6
        files = sorted((f for f in os.listdir(self.spool) if f.endswith(".jpg")))
        total = sum(os.path.getsize(os.path.join(self.spool, f)) for f in files)
        while files and total > limit:
            f = files.pop(0)
            total -= os.path.getsize(os.path.join(self.spool, f))
            for ext in ("", ".json"):
                try:
                    os.remove(os.path.join(self.spool, f + ext))
                except OSError:
                    pass
            log.warning("spool full: oldest image %s removed without upload", f)

    def _client(self):
        if self._s3 is None:
            import boto3
            from botocore.config import Config
            self._s3 = boto3.client("s3", region_name=self.ucfg["region"], config=Config(
                connect_timeout=float(self.ucfg["connect_timeout_s"]), read_timeout=float(self.ucfg["read_timeout_s"]),
                retries={"max_attempts": 1}))
        return self._s3

    def _flush_spool(self):
        if time.monotonic() < self._next_retry:
            return
        for f in sorted(x for x in os.listdir(self.spool) if x.endswith(".jpg")):
            path = os.path.join(self.spool, f)
            try:
                with open(path + ".json") as jf:
                    meta = json.load(jf)
                with open(path, "rb") as bf:
                    body = bf.read()
                kwargs = dict(Bucket=self.ucfg["bucket"], Key=meta["key"], Body=body, ContentType="image/jpeg")
                if meta.get("tags"):
                    kwargs["Tagging"] = _tag_string(meta["tags"])
                self._client().put_object(**kwargs)
            except Exception as e:
                self.stats["failed"] += 1
                self._next_retry = time.monotonic() + 60.0
                log.warning("S3 upload failed (%s: %s); %s kept in spool, retry in 60 s",
                            type(e).__name__, str(e)[:120], f)
                return
            self.stats["uploaded"] += 1
            for ext in ("", ".json"):
                try:
                    os.remove(path + ext)
                except OSError:
                    pass
            log.info("S3 saved s3://%s/%s", self.ucfg["bucket"], meta["key"])
