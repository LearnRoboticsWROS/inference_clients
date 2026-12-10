# -*- coding: utf-8 -*-
"""
Labels made on the Jetson, saved in a layout that Roboflow imports as it is.

    <data_dir>/dataset/<station>_det/labeled/<name>.jpg + <name>.xml   detection: image + Pascal VOC boxes
    <data_dir>/dataset/<station>_det/null/<name>.jpg + <name>.xml      checked by the operator: no defect
    <data_dir>/dataset/lip_cla/NOK/<name>_*.png                        lip classifier: 224x224 patches,
    <data_dir>/dataset/lip_cla/OK/<name>_*.png                         one folder per class
    <data_dir>/dataset/labels.jsonl                                    one line per saved label (traceability)

<name> = <site>_<station>_<date>_<time+cycle>_f<frame>, e.g. nice_lip_20261211_093015c17_f012.
The images are the frames exactly as the models saw them (ROI crop), so they can be added to the
Roboflow project the model was trained in: drop the `labeled` folder into the upload page (images and
XML are matched by name) and the `lip_cla` folder into the classification project.

A background thread copies new files to s3://<bucket>/<site>/<dataset.prefix>/..., a couple of minutes
after they were written so that a label corrected at once is uploaded only in its final form.
"""
import json
import logging
import os
import re
import threading
import time
from xml.sax.saxutils import escape

import cv2

from . import config as cfgmod
from .models import to_bgr
from .stations import crop_patch_with_margin

log = logging.getLogger("big400.dataset")

REC_RE = re.compile(r"^cycles/\d{8}/[A-Za-z0-9_\-]+$")


def frame_name(site, station, rec, i):
    _, day, cyc = rec.split("/")
    return f"{site}_{station}_{day}_{cyc.replace('_', '')}_f{int(i):03d}"


def voc_xml(filename, w, h, boxes):
    objs = "".join(
        "  <object>\n    <name>%s</name>\n    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n"
        "    <difficult>0</difficult>\n    <bndbox><xmin>%d</xmin><ymin>%d</ymin><xmax>%d</xmax><ymax>%d</ymax></bndbox>\n"
        "  </object>\n" % (escape(b["cls"]), b["x0"], b["y0"], b["x1"], b["y1"]) for b in boxes)
    return ("<annotation>\n  <folder></folder>\n  <filename>%s</filename>\n"
            "  <size><width>%d</width><height>%d</height><depth>3</depth></size>\n  <segmented>0</segmented>\n%s"
            "</annotation>\n" % (escape(filename), w, h, objs))


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / union if union > 0 else 0.0


class Dataset:
    def __init__(self, cfg):
        self.cfg = cfg
        self.site = cfg["site"]
        self.data = cfgmod.resolve(cfg["data_dir"])
        self.root = os.path.join(self.data, "dataset")
        self.nok_classes = {"crack"}             # operator boxes of these classes become NOK patches
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ reading recorded cycles
    def cycle(self, rec, station):
        if not REC_RE.match(rec) or not re.match(r"^\w+$", station):
            raise ValueError("bad cycle id")
        with open(os.path.join(self.data, rec, station, "cycle.json")) as f:
            return json.load(f)

    def frame_path(self, rec, station, i):
        if not REC_RE.match(rec) or not re.match(r"^\w+$", station):
            raise ValueError("bad cycle id")
        return os.path.join(self.data, rec, station, f"f{int(i):03d}.png")

    def labels_of(self, rec, station):
        """{frame index: label} saved for this cycle (last one wins)."""
        out = {}
        try:
            with open(os.path.join(self.root, "labels.jsonl")) as f:
                for line in f:
                    e = json.loads(line)
                    if e["rec"] == rec and e["station"] == station:
                        if e.get("removed"):
                            out.pop(e["frame"], None)
                        else:
                            out[e["frame"]] = e
        except FileNotFoundError:
            pass
        return out

    # ------------------------------------------------------------------ writing labels
    def _remove(self, name, station):
        """Delete the files of an earlier label of the same frame. Returns their dataset-relative paths."""
        gone = []
        for sub in (f"{station}_det/labeled", f"{station}_det/null", f"{station}_cla/NOK", f"{station}_cla/OK"):
            d = os.path.join(self.root, sub)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if fn == name + ".jpg" or fn == name + ".xml" or fn.startswith(name + "_"):
                    os.remove(os.path.join(d, fn))
                    gone.append(f"{sub}/{fn}")
        return gone

    def save(self, rec, station, i, boxes, info=None):
        """boxes: [{"x0","y0","x1","y1","cls"}] in pixels of the recorded frame; [] = no defect (null image)."""
        meta = self.cycle(rec, station)
        frame = meta["frames"][int(i)]
        work = cv2.imread(self.frame_path(rec, station, i), cv2.IMREAD_GRAYSCALE)
        if work is None:
            raise ValueError("frame image not found")
        h, w = work.shape[:2]
        clean = []
        for b in boxes:
            x0, x1 = sorted((int(round(float(b["x0"]))), int(round(float(b["x1"])))))
            y0, y1 = sorted((int(round(float(b["y0"]))), int(round(float(b["y1"])))))
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 >= 3 and y1 - y0 >= 3:
                clean.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "cls": str(b["cls"]).strip()})
        name = frame_name(self.site, station, rec, i)
        with self._lock:
            stale = self._remove(name, station)
            sub = f"{station}_det/{'labeled' if clean else 'null'}"
            os.makedirs(os.path.join(self.root, sub), exist_ok=True)
            files = [f"{sub}/{name}.jpg", f"{sub}/{name}.xml"]
            cv2.imwrite(os.path.join(self.root, files[0]), to_bgr(work), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(os.path.join(self.root, files[1]), "w") as f:
                f.write(voc_xml(name + ".jpg", w, h, clean))
            files += self._patches(meta, frame, work, clean, name, station)
            entry = {"t": round(time.time(), 1), "name": name, "rec": rec, "station": station, "frame": int(i),
                     "boxes": clean, "null": not clean, "files": files, "cycle": meta.get("cycle"),
                     "model_status": meta.get("status"), "model_frame_defect": frame.get("defect"),
                     "params": meta.get("params"), **(info or {})}
            with open(os.path.join(self.root, "labels.jsonl"), "a") as f:
                f.write(json.dumps(entry) + "\n")
            stale = [s for s in stale if s not in files]
            if stale:
                with open(os.path.join(self.root, ".stale.jsonl"), "a") as f:
                    f.write(json.dumps(stale) + "\n")
        return entry

    def remove(self, rec, station, i):
        name = frame_name(self.site, station, rec, i)
        with self._lock:
            stale = self._remove(name, station)
            with open(os.path.join(self.root, "labels.jsonl"), "a") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "name": name, "rec": rec, "station": station,
                                    "frame": int(i), "removed": True}) + "\n")
            if stale:
                with open(os.path.join(self.root, ".stale.jsonl"), "a") as f:
                    f.write(json.dumps(stale) + "\n")
        return len(stale)

    def _patches(self, meta, frame, work, boxes, name, station):
        """Lip only: the patches the classifier would see, cut exactly as the station cuts them."""
        p = meta.get("params") or {}
        if p.get("type") != "lip_cascade":
            return []
        margin, size = float(p.get("patch_margin", 0.35)), int(p.get("patch_size", 224))
        out = []

        def cut(det, label, tag):
            patch, _ = crop_patch_with_margin(work, det, margin)
            if patch.size == 0:
                return
            patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
            rel = f"{station}_cla/{label}/{name}_{tag}.png"
            os.makedirs(os.path.dirname(os.path.join(self.root, rel)), exist_ok=True)
            cv2.imwrite(os.path.join(self.root, rel), patch)
            out.append(rel)

        cands = frame.get("cands", [])
        if not boxes:                                   # operator: nothing here -> every model candidate is OK
            for c in cands:
                cut(c["det"], "OK", f"m{c['rank']}")
            return out
        human = [b for b in boxes if b["cls"].lower() in self.nok_classes]
        for k, b in enumerate(human):
            cut({"x": (b["x0"] + b["x1"]) / 2.0, "y": (b["y0"] + b["y1"]) / 2.0,
                 "width": b["x1"] - b["x0"], "height": b["y1"] - b["y0"]}, "NOK", f"h{k}")
        for c in cands:                                 # the model's own box on a real crack: what it sees in production
            d = c["det"]
            box = (d["x"] - d["width"] / 2, d["y"] - d["height"] / 2, d["x"] + d["width"] / 2, d["y"] + d["height"] / 2)
            if any(_iou(box, (b["x0"], b["y0"], b["x1"], b["y1"])) >= 0.3 for b in human):
                cut(d, "NOK", f"m{c['rank']}")
        return out


class DatasetSync(threading.Thread):
    """Copies the dataset folder to S3. Never deletes local files."""

    def __init__(self, cfg, root):
        super().__init__(name="dataset-sync", daemon=True)
        self.cfg = cfg
        self.root = root
        self.enabled = bool(cfg["dataset"]["upload"]) and bool(cfg["upload"]["enabled"])
        self.delay = float(cfg["dataset"]["upload_delay_s"])
        self.prefix = f"{cfg['site']}/{cfg['dataset']['prefix']}"
        self.bucket = cfg["upload"]["bucket"]
        self._index_path = os.path.join(root, ".uploaded.json")
        self._index = {}
        self._now = threading.Event()
        self._s3 = None
        self.stats = {"uploaded": 0, "pending": 0, "failed": 0, "last_error": "", "target": f"s3://{self.bucket}/{self.prefix}/"}

    def sync_now(self):
        self._now.set()

    def _client(self):
        if self._s3 is None:
            import boto3
            from botocore.config import Config
            u = self.cfg["upload"]
            self._s3 = boto3.client("s3", region_name=u["region"], config=Config(
                connect_timeout=float(u["connect_timeout_s"]), read_timeout=float(u["read_timeout_s"]),
                retries={"max_attempts": 2}))
        return self._s3

    def _files(self):
        for d, _, names in os.walk(self.root):
            for n in names:
                if not n.startswith("."):
                    p = os.path.join(d, n)
                    yield os.path.relpath(p, self.root), p

    def run(self):
        try:
            with open(self._index_path) as f:
                self._index = json.load(f)
        except (OSError, ValueError):
            self._index = {}
        while True:
            forced = self._now.wait(20.0)
            self._now.clear()
            if not self.enabled or not os.path.isdir(self.root):
                continue
            try:
                self._pass(0.0 if forced else self.delay)
            except Exception as e:
                self.stats["failed"] += 1
                self.stats["last_error"] = f"{type(e).__name__}: {str(e)[:160]}"
                log.warning("dataset upload failed: %s", self.stats["last_error"])

    def _pass(self, delay):
        now, pending, changed = time.time(), 0, False
        for rel, path in sorted(self._files()):
            st = os.stat(path)
            sig = [int(st.st_mtime), st.st_size]
            if self._index.get(rel) == sig:
                continue
            if now - st.st_mtime < delay:
                pending += 1
                continue
            ctype = {".jpg": "image/jpeg", ".png": "image/png", ".xml": "application/xml"}.get(os.path.splitext(rel)[1], "text/plain")
            with open(path, "rb") as f:
                self._client().put_object(Bucket=self.bucket, Key=f"{self.prefix}/{rel}", Body=f.read(), ContentType=ctype)
            self._index[rel] = sig
            self.stats["uploaded"] += 1
            changed = True
        self.stats["pending"] = pending
        self.stats["last_error"] = ""
        if changed:
            with open(self._index_path + ".tmp", "w") as f:
                json.dump(self._index, f)
            os.replace(self._index_path + ".tmp", self._index_path)
            log.info("dataset: %d files on %s", len(self._index), self.stats["target"])
        self._delete_stale()

    def _delete_stale(self):
        """Files of a label that was changed after its upload: remove them from S3 if we are allowed to."""
        p = os.path.join(self.root, ".stale.jsonl")
        if not os.path.exists(p):
            return
        with open(p) as f:
            stale = [rel for line in f for rel in json.loads(line)]
        left = []
        for rel in stale:
            if os.path.exists(os.path.join(self.root, rel)) or rel not in self._index:
                continue                                 # written again with the same name, or never uploaded
            try:
                self._client().delete_object(Bucket=self.bucket, Key=f"{self.prefix}/{rel}")
                self._index.pop(rel, None)
            except Exception as e:
                left.append(rel)
                self.stats["last_error"] = f"cannot delete replaced files on S3 ({type(e).__name__}); see dataset/.stale.jsonl"
        with open(p + ".tmp", "w") as f:
            if left:
                f.write(json.dumps(left) + "\n")
        os.replace(p + ".tmp", p)
