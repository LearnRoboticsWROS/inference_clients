"""Upload the labels made in the console to the Roboflow projects that train the models.

    python tools/roboflow_upload.py det PROJECT --sessions S1 S2 ...     images + VOC boxes (labeled and null)
    python tools/roboflow_upload.py cla PROJECT --sessions S1 S2 ...     patches, class = folder name (OK / NOK)

Only the frames of the named sessions are sent: TRAIN sessions, never CONTROL or TEST.

All the frames of one bottle go to the same split (train or valid), so that the validation score on Roboflow
is not flattered by near-identical photos. What has been uploaded is remembered in dataset/roboflow_uploaded.jsonl:
running the command again sends only what is new. The API key is read from config/secrets.env and never printed.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import sys
import threading

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from big400 import config                                    # noqa: E402
from big400.report import load_session                       # noqa: E402

API = "https://api.roboflow.com"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def api_key():
    k = os.environ.get("ROBOFLOW_API_KEY", "")
    if not k:
        with open(os.path.join(HERE, "config", "secrets.env")) as f:
            for line in f:
                if line.startswith("ROBOFLOW_API_KEY="):
                    k = line.split("=", 1)[1].strip()
    if not k:
        raise SystemExit("ROBOFLOW_API_KEY not found")
    return k


def split_of(fn, valid_pct):
    """Same split for every frame of a cycle: the name holds day and cycle (..._20261212_013543c124_f027...)."""
    m = re.search(r"_(\d{8}_\d{6}[cm]\d+)_f\d+", fn)
    h = int(hashlib.md5((m.group(1) if m else fn).encode()).hexdigest(), 16) % 100
    return "valid" if h < valid_pct else "train"


def safe(e):
    return re.sub(r"api_key=[^&\s]+", "api_key=***", str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["det", "cla"])
    ap.add_argument("project")
    ap.add_argument("--station", default="lip")
    ap.add_argument("--sessions", nargs="+", required=True, help="only frames of the cycles of these sessions (TRAIN only)")
    ap.add_argument("--batch", default="nice-campaign")
    ap.add_argument("--valid-pct", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    cfg = config.load()
    root = os.path.join(config.resolve(cfg["data_dir"]), "dataset")
    key = api_key()
    log = os.path.join(root, "roboflow_uploaded.jsonl")
    done = set()
    if os.path.exists(log):
        with open(log) as f:
            for line in f:
                e = json.loads(line)
                if e["project"] == a.project:
                    done.add(e["file"])

    items = []                                               # (dataset-relative image, annotation name, annotation text)
    if a.kind == "det":
        for sub in ("labeled", "null"):
            for img in sorted(glob.glob(os.path.join(root, f"{a.station}_det", sub, "*.jpg"))):
                xml = img[:-4] + ".xml"
                if os.path.exists(xml):
                    with open(xml) as f:
                        items.append((os.path.relpath(img, root), os.path.basename(xml), f.read()))
    else:
        for cls in sorted(os.listdir(os.path.join(root, f"{a.station}_cla"))):
            for img in sorted(glob.glob(os.path.join(root, f"{a.station}_cla", cls, "*.png"))):
                items.append((os.path.relpath(img, root), cls, cls))
    keep = set()                                             # "20261212_013543c124": cycles of the chosen sessions
    for name in a.sessions:
        _, cycles = load_session(os.path.join(os.path.dirname(root), "sessions", name + ".jsonl"))
        for c in cycles:
            m = re.search(r"(\d{8})/(\d{6})_([cm]\d+)$", c["id"])
            if m and not c.get("void") and not c.get("deleted"):
                keep.add(f"{m.group(1)}_{m.group(2)}{m.group(3)}")
    n_all = len(items)
    items = [x for x in items if (re.search(r"_(\d{8}_\d{6}[cm]\d+)_f\d+", x[0]) or [None, None])[1] in keep]
    print(f"{n_all - len(items)} files left out: not from {', '.join(a.sessions)}", flush=True)
    items = [x for x in items if x[0] not in done]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} files to upload to {a.project} ({len(done)} already there)", flush=True)

    lock = threading.Lock()
    stats = {"ok": 0, "duplicate": 0, "failed": 0}

    def one(item):
        rel, ann_name, ann_text = item
        fn = os.path.basename(rel)
        try:
            with open(os.path.join(root, rel), "rb") as f:
                r = requests.post(f"{API}/dataset/{a.project}/upload", params={"api_key": key, "batch": a.batch},
                                  data={"name": fn, "split": split_of(fn, a.valid_pct)},
                                  files={"file": (fn, f, "image/png" if fn.endswith(".png") else "image/jpeg")}, timeout=300)
            j = r.json()
            image_id = j.get("id")
            if not image_id:
                raise RuntimeError(f"upload: {r.status_code} {json.dumps(j)[:200]}")
            dup = bool(j.get("duplicate"))
            r = requests.post(f"{API}/dataset/{a.project}/annotate/{image_id}",
                              params={"api_key": key, "name": ann_name, "overwrite": "true"},
                              data=json.dumps({"annotationFile": ann_text, "labelmap": None}),
                              headers={"Content-Type": "application/json"}, timeout=120)
            j2 = r.json() if r.content else {}
            if r.status_code != 200 or j2.get("error"):
                raise RuntimeError(f"annotate: {r.status_code} {json.dumps(j2)[:200]}")
            with lock:
                stats["duplicate" if dup else "ok"] += 1
                with open(log, "a") as f:
                    f.write(json.dumps({"project": a.project, "file": rel, "id": image_id, "split": split_of(fn, a.valid_pct),
                                        "duplicate": dup}) + "\n")
                n = stats["ok"] + stats["duplicate"] + stats["failed"]
                if n % 25 == 0:
                    print(f"  {n}/{len(items)} {stats}", flush=True)
        except Exception as e:                               # noqa: BLE001  keep going, the next run retries
            with lock:
                stats["failed"] += 1
                print(f"  FAILED {rel}: {safe(e)}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, items))
    print(f"done: {stats}", flush=True)


if __name__ == "__main__":
    main()
