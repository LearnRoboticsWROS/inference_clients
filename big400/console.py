#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIG400 console: a web page for capture, manual inference, validation and labelling.

    http://<jetson>:8080        (port: console.port in config/big400.yaml)

It is a client of the vision service (same Unix socket as the orchestrator) and never
touches the cameras or the PLC itself:

    Production         what the operator sees: the pictures of the bottle while it is inspected, with
                       the boxes, the answer OK / NOK and the counters
    Capture            live view of a camera, one key = one photo on local disk
    Manual inference   one key = one inspection window; every photo is saved, raw and annotated
    Validation         every PLC cycle is listed with the answer of the system; the operator says
                       what the bottle really is, looks at the frames and draws the boxes
    Report             confusion matrix and confidence bounds of a session

Production is not affected: a PLC trigger always wins over anything started from here, and
stopping the console changes nothing for the PLC.

Run:  python -m big400.console [--config config/big400.yaml]
"""
import argparse
import collections
import functools
import json
import logging
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

from . import config as cfgmod
from . import report
from .dataset import REC_RE, Dataset, DatasetSync
from .ipc import IpcClient

log = logging.getLogger("big400.console")
HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")


class Console:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = cfgmod.resolve(cfg["data_dir"])
        self.sessions_dir = os.path.join(self.data, "sessions")
        self.live_dir = cfg["preview"]["dir"] if cfg["preview"]["enabled"] else "/dev/shm/big400"
        os.makedirs(self.sessions_dir, exist_ok=True)
        self.ds = Dataset(cfg)
        self.sync = DatasetSync(cfg, self.ds.root)
        self.link = IpcClient(cfg["ipc"]["socket"], self._on_msg)
        self.lock = threading.RLock()
        self.status, self.status_t = {}, 0.0
        self.status_wall = self.res_wall = 0.0         # production view: when the last status / result came in
        self.last_res = {}                             # last answer of each station
        self.count_path = os.path.join(self.data, "production_count.json")
        self.count = self._load_count()
        self.n_stations = sum(1 for s in cfg["stations"].values() if s["enabled"])
        self.cycles = collections.OrderedDict()        # recent cycles seen on the link, by id
        self.waiters = {}
        self.session = None
        self._seq = 0
        self._snap_locks = collections.defaultdict(threading.Lock)
        self.push_stats = {}
        self.kinds = [str(k) for k in (cfg["console"].get("kinds") or [])]
        report.configure(cfg)
        self.rows = max(1, int(cfg["console"].get("rows") or 60))    # rows of the session shown in the page
        self.classes = {name: self._classes(name) for name in cfg["stations"]}
        self._resume_session()

    def start(self):
        self.link.start()
        self.sync.start()

    # ------------------------------------------------------------------ models / classes
    def _classes(self, station):
        """Class names the operator can choose from: those of the detector of the station."""
        try:
            m = self.cfg["models"][self.cfg["stations"][station]["detector"]]
            with open(os.path.splitext(cfgmod.resolve(m["engine"]))[0] + ".json") as f:
                own = [c for c in json.load(f)["classes"] if not c.startswith("background")]
        except (OSError, KeyError, ValueError):
            own = ["crack"]
        # classes the model does not know yet can be labelled too (a new class for the next training)
        return own + [c for c in (self.cfg["console"].get("label_classes") or []) if c not in own]

    # ------------------------------------------------------------------ link with the vision service
    def _next(self):
        with self.lock:
            self._seq += 1
            return self._seq

    def _wait(self, key, timeout):
        ev = threading.Event()
        with self.lock:
            self.waiters[key] = [ev, None]
        ok = ev.wait(timeout)
        with self.lock:
            return self.waiters.pop(key)[1] if ok else self.waiters.pop(key, [None, None])[1]

    def _deliver(self, key, payload):
        w = self.waiters.get(key)
        if w is not None:
            w[1] = payload
            w[0].set()

    def _on_msg(self, msg):
        t = msg.get("type")
        with self.lock:
            if t == "status":
                self.status, self.status_t, self.status_wall = msg, time.monotonic(), time.time()
                self._count_done()
            elif t == "snapshot":
                self._deliver(("snap", msg.get("req")), msg)
            elif t == "result":
                cid = msg.get("rec") or f"norec/{msg.get('cycle')}"
                c = self.cycles.setdefault(cid, {"id": cid, "cycle": msg.get("cycle"), "mode": msg.get("mode", "plc"),
                                                 "t": round(time.time(), 1), "results": {}, "recorded": []})
                c["results"][msg["station"]] = {k: msg.get(k) for k in ("status", "frames", "elapsed_ms", "frame_ms", "note")}
                self.res_wall = time.time()
                self.last_res[msg["station"]] = {"status": msg.get("status"), "frames": msg.get("frames"), "mode": c["mode"]}
                while len(self.cycles) > 300:
                    self.cycles.popitem(last=False)
                self._deliver(("result", c["mode"], msg.get("cycle"), msg["station"]), dict(msg, id=cid))
                if c["mode"] == "plc" and self.session is not None:
                    self._session_cycle(c)
            elif t == "recorded":
                c = self.cycles.get(msg.get("rec"))
                if c is not None and msg["station"] not in c["recorded"]:
                    c["recorded"].append(msg["station"])
                self._deliver(("recorded", msg.get("rec"), msg["station"]), msg)

    def stations_state(self):
        fresh = self.link.connected and time.monotonic() - self.status_t < 3.0
        out = {}
        for name, s in self.cfg["stations"].items():
            if not s["enabled"]:
                continue
            st = self.status.get("stations", {}).get(name, {}) if fresh else {}
            out[name] = {"ready": bool(st.get("ready")), "state": st.get("state", "NO LINK"), "detail": st.get("detail", ""),
                         "window_s": s["window_s"], "classes": self.classes[name], "type": s["type"]}
        return out

    # ------------------------------------------------------------------ production view
    def _load_count(self):
        try:
            with open(self.count_path) as f:
                d = json.load(f)
            return {"since": float(d["since"]), **{k: int(d[k]) for k in ("total", "ok", "nok", "err")}}
        except (OSError, ValueError, KeyError, TypeError):
            return {"since": round(time.time()), "total": 0, "ok": 0, "nok": 0, "err": 0}

    def _save_count(self):
        with open(self.count_path + ".tmp", "w") as f:
            json.dump(self.count, f)
        os.replace(self.count_path + ".tmp", self.count_path)

    def count_reset(self):
        with self.lock:
            self.count = {"since": round(time.time()), "total": 0, "ok": 0, "nok": 0, "err": 0}
            self._save_count()

    def _count_done(self):
        """Bottles of the production view: a PLC cycle counts once, when every station has answered
        (or 1.5 s after the first answer)."""
        now, changed = time.time(), False
        for c in list(self.cycles.values())[-8:]:
            if c["mode"] != "plc" or c.get("counted"):
                continue
            if len(c["results"]) >= self.n_stations or now - c["t"] > 1.5:
                c["counted"] = changed = True
                v = report.verdict(c["results"], list(c["results"]))
                self.count["total"] += 1
                self.count[{"OK": "ok", "NOK": "nok"}.get(v, "err")] += 1
        if changed:
            self._save_count()

    def prod_state(self):
        """What the production view shows: is a bottle being inspected, the last answer, the counters and the
        time of the last picture of each station (frames written by the vision service during the cycle)."""
        with self.lock:
            self._count_done()
            now, st, img_t = time.time(), {}, 0.0
            for name, s in self.stations_state().items():
                try:
                    t = os.path.getmtime(os.path.join(self.live_dir, f"prod_{name}.jpg"))
                except OSError:
                    t = 0.0
                img_t = max(img_t, t)
                st[name] = {"ready": s["ready"], "state": s["state"], "detail": s["detail"], "img_t": t,
                            "last": self.last_res.get(name)}
            running = any(s["state"] == "RUNNING" for s in st.values())
            busy = (running and self.status_wall - self.res_wall > 0.25) or (img_t - self.res_wall > 0.6 and now - img_t < 1.0)
            cyc = list(self.cycles.values())
            last = None
            if cyc:
                c = cyc[-1]
                last = {"cycle": c["cycle"], "mode": c["mode"], "t": c["t"],
                        "verdict": report.verdict(c["results"], list(c["results"])),
                        "results": {k: r.get("status") for k, r in c["results"].items()}}
            recent = [{"cycle": c["cycle"], "t": c["t"], "verdict": report.verdict(c["results"], list(c["results"]))}
                      for c in cyc if c["mode"] == "plc"][-40:]
            return {"link": self.link.connected, "busy": busy, "stations": st, "last": last,
                    "count": dict(self.count), "recent": recent}

    # ------------------------------------------------------------------ capture / live / manual inference
    def snapshot(self, station, save, full=False):
        if station not in self.cfg["stations"]:
            raise ValueError("unknown station")
        with self._snap_locks[station]:
            req = self._next()
            if save:
                d = os.path.join(self.data, "capture", time.strftime("%Y%m%d"))
                path = os.path.join(d, f"{station}_{time.strftime('%H%M%S')}_{req:04d}.png")
            else:
                path = os.path.join(self.live_dir, f"live_{station}.jpg")
            if not self.link.send({"type": "snapshot", "station": station, "req": req, "path": path,
                                   "save": bool(save), "full": bool(full), "max_w": 900}):
                return {"ok": False, "note": "vision service not connected"}
            ans = self._wait(("snap", req), 4.0 if save else 1.5)
            return ans or {"ok": False, "note": "no answer (a cycle is running?)"}

    def capture_info(self):
        d = os.path.join(self.data, "capture", time.strftime("%Y%m%d"))
        try:
            files = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.endswith("_full.png") and not f.startswith("."))
        except OSError:
            files = []
        return {"dir": d, "count": len(files), "last": files[-8:]}

    def capture_delete(self, name=None):
        """Delete one photo of today (with its full frame), or all of them when no name is given."""
        d = os.path.join(self.data, "capture", time.strftime("%Y%m%d"))
        names = [name] if name else ([f for f in os.listdir(d) if f.endswith(".png")] if os.path.isdir(d) else [])
        for f in names:
            if not re.match(r"^[\w\-]+\.png$", f):
                raise ValueError("bad file name")
            for p in (os.path.join(d, f), os.path.join(d, f[:-4] + "_full.png")):
                if os.path.exists(p):
                    os.remove(p)

    def cycle_delete(self, cid):
        """Remove a cycle everywhere: recorded photos, labels made on them, its line in the open session."""
        if not REC_RE.match(cid):
            raise ValueError("bad cycle id")
        base = os.path.join(self.data, cid)
        if os.path.isdir(base):
            for st in os.listdir(base):
                if os.path.isdir(os.path.join(base, st)):
                    for i in list(self.ds.labels_of(cid, st)):
                        self.ds.remove(cid, st, i)
            shutil.rmtree(base, ignore_errors=True)
        with self.lock:
            self.cycles.pop(cid, None)
            if self.session is not None and cid in self.session["entries"]:
                del self.session["entries"][cid]
                self._event({"ev": "delete", "id": cid})

    def session_delete(self, name):
        """Delete a session with the photos and labels of all its cycles."""
        if not NAME_RE.match(name or "") or not os.path.exists(self._session_path(name)):
            raise ValueError("unknown session")
        with self.lock:
            if self.session is not None and self.session["name"] == name:
                self.session = None
                try:
                    os.remove(os.path.join(self.sessions_dir, ".active"))
                except OSError:
                    pass
        for c in report.load_session(self._session_path(name))[1]:
            self.cycle_delete(c["id"])
        os.remove(self._session_path(name))
        if os.path.exists(self._session_path(name)[:-6] + ".report.txt"):
            os.remove(self._session_path(name)[:-6] + ".report.txt")
        self.sync.sync_now()

    def manual(self, station, window_s=None):
        if station not in self.cfg["stations"]:
            raise ValueError("unknown station")
        n = self._next()
        window = float(window_s) if window_s else float(self.cfg["stations"][station]["window_s"])
        msg = {"type": "trigger", "cycle": n, "stations": [station], "mode": "manual", "window_s": window}
        with self.lock:
            self.waiters[("result", "manual", n, station)] = [threading.Event(), None]
        if not self.link.send(msg):
            self.waiters.pop(("result", "manual", n, station), None)
            return {"ok": False, "note": "vision service not connected"}
        w = self.waiters[("result", "manual", n, station)]
        w[0].wait(window + 4.0)
        with self.lock:
            res = self.waiters.pop(("result", "manual", n, station))[1]
        if res is None:
            return {"ok": False, "note": "no answer from the vision service"}
        if res["status"] in ("BUSY", "ERR_NOT_READY"):
            return {"ok": False, "note": res.get("note") or res["status"], "status": res["status"]}
        out = {"ok": True, "id": res["id"], "status": res["status"], "frames": res["frames"], "elapsed_ms": res["elapsed_ms"]}
        if res["frames"]:
            path = os.path.join(self.data, res["id"], station, "cycle.json")
            t_end = time.monotonic() + 10.0
            while not os.path.exists(path) and time.monotonic() < t_end:        # the recorder writes after the answer
                time.sleep(0.1)
            out["recorded"] = os.path.exists(path)
            out["dir"] = os.path.join(self.data, res["id"], station)
        return out

    # ------------------------------------------------------------------ copies to S3 on request
    def _push_files(self, kind, ref):
        """(local file, S3 key) pairs of what one upload button sends: <site>/capture/<day>/,
        <site>/manual/<day>/<run>/, <site>/validation/<session>/."""
        site, out = self.cfg["site"], []

        def walk(base, prefix):
            for d, _, names in os.walk(base):
                for f in sorted(names):
                    if not f.startswith("."):
                        path = os.path.join(d, f)
                        out.append((path, f"{prefix}/{os.path.relpath(path, base)}"))

        if kind == "capture":
            day = ref if re.match(r"^\d{8}$", ref or "") else time.strftime("%Y%m%d")
            walk(os.path.join(self.data, "capture", day), f"{site}/capture/{day}")
        elif kind == "manual":
            if not REC_RE.match(ref or ""):
                raise ValueError("bad cycle id")
            _, day, run = ref.split("/")
            walk(os.path.join(self.data, ref), f"{site}/manual/{day}/{run}")
        elif kind == "validation":
            if not NAME_RE.match(ref or "") or not os.path.exists(self._session_path(ref)):
                raise ValueError("unknown session")
            meta, cycles = report.load_session(self._session_path(ref))
            rep = self._session_path(ref)[:-6] + ".report.txt"
            with open(rep, "w") as f:
                f.write(report.text(meta, cycles) + "\n")
            base = f"{site}/validation/{ref}"
            out += [(self._session_path(ref), f"{base}/session.jsonl"), (rep, f"{base}/report.txt")]
            for e in cycles:                              # photos: wrong cycles and every single frame taken by hand
                wrong = report.outcome_of(e) in ("FN", "FP", "ERR")
                if (wrong or e.get("mode") == "shot") and REC_RE.match(e["id"]):
                    _, day, run = e["id"].split("/")
                    walk(os.path.join(self.data, e["id"]), f"{base}/cycles/{day}_{run}")
        else:
            raise ValueError("unknown kind of upload")
        return out

    def push(self, kind, ref):
        files = self._push_files(kind, ref)
        with self.lock:
            if self.push_stats.get("running"):
                return {"ok": False, "note": "another upload is running"}
            if not self.sync.enabled:
                return {"ok": False, "note": "S3 upload is disabled in the configuration"}
            if not files:
                return {"ok": False, "note": "nothing to upload"}
            target = "/".join(files[0][1].split("/")[:3 if kind != "manual" else 4])
            self.push_stats = {"running": True, "what": kind, "total": len(files), "done": 0, "skipped": 0, "failed": 0,
                               "error": "", "target": f"s3://{self.sync.bucket}/{target}/"}
        threading.Thread(target=self._push_run, args=(files, self.push_stats), daemon=True, name="s3-push").start()
        return {"ok": True, "total": len(files), "target": self.push_stats["target"]}

    def _push_run(self, files, st):
        idx_path = os.path.join(self.data, ".pushed.json")
        try:
            with open(idx_path) as f:
                idx = json.load(f)
        except (OSError, ValueError):
            idx = {}
        try:
            for path, key in files:
                try:
                    s = os.stat(path)
                    sig = [int(s.st_mtime), s.st_size]
                    if idx.get(key) == sig:               # already there, unchanged
                        st["skipped"] += 1
                        continue
                    ctype = {".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json"}.get(
                        os.path.splitext(path)[1], "text/plain")
                    with open(path, "rb") as f:
                        self.sync._client().put_object(Bucket=self.sync.bucket, Key=key, Body=f.read(), ContentType=ctype)
                    idx[key] = sig
                    st["done"] += 1
                except Exception as e:
                    st["failed"] += 1
                    st["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                    log.warning("S3 upload of %s failed: %s", key, st["error"])
                    if st["failed"] >= 3:                 # no network or no permission: stop, the button can be pressed again
                        break
        finally:
            try:
                with open(idx_path, "w") as f:
                    json.dump(idx, f)
            except OSError:
                pass
            st["running"] = False
            log.info("S3 upload %s: %d sent, %d already there, %d failed -> %s", st["what"], st["done"], st["skipped"],
                     st["failed"], st["target"])

    # ------------------------------------------------------------------ recorded cycles
    def cycle_detail(self, cid):
        if not REC_RE.match(cid):
            raise ValueError("bad cycle id")
        base = os.path.join(self.data, cid)
        out = {"id": cid, "stations": {}, "labels": {}}
        for st in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if os.path.exists(os.path.join(base, st, "cycle.json")):
                out["stations"][st] = self.ds.cycle(cid, st)
                out["labels"][st] = {str(k): {"boxes": v["boxes"], "null": v["null"]} for k, v in self.ds.labels_of(cid, st).items()}
        return out

    # ------------------------------------------------------------------ sessions
    def _session_path(self, name):
        return os.path.join(self.sessions_dir, name + ".jsonl")

    def _event(self, e):
        e = dict(e, t=round(time.time(), 1))
        with open(self.session["path"], "a") as f:
            f.write(json.dumps(e) + "\n")

    def _resume_session(self):
        try:
            with open(os.path.join(self.sessions_dir, ".active")) as f:
                name = f.read().strip()
        except OSError:
            return
        if NAME_RE.match(name) and os.path.exists(self._session_path(name)):
            self._open_session(name)

    def _open_session(self, name):
        meta, cycles = report.load_session(self._session_path(name))
        self.session = {"name": name, "path": self._session_path(name), "judged": meta.get("judged", ["lip"]),
                        "default_truth": meta.get("default_truth", ""), "bottle": meta.get("bottle", ""),
                        "default_kind": meta.get("default_kind", ""),
                        "entries": collections.OrderedDict((c["id"], c) for c in cycles)}

    def session_start(self, name, judged, truth):
        if not NAME_RE.match(name or ""):
            raise ValueError("session name: letters, digits, - and _ only")
        judged = [s for s in (judged or self.cfg["console"]["judged"]) if s in self.cfg["stations"]] or ["lip"]
        with self.lock:
            new = not os.path.exists(self._session_path(name))
            self.session = {"name": name, "path": self._session_path(name), "judged": judged,
                            "default_truth": truth or "", "bottle": "", "default_kind": "",
                            "entries": collections.OrderedDict()}
            if new:
                self._event({"ev": "start", "name": name, "judged": judged, "default_truth": truth or "",
                             "stations": {s: self.cfg["stations"][s].get("detector") for s in judged},
                             "models": {k: v.get("model_id") for k, v in self.cfg["models"].items()}})
            else:
                self._open_session(name)
                self.session["default_truth"] = truth or self.session["default_truth"]
            with open(os.path.join(self.sessions_dir, ".active"), "w") as f:
                f.write(name)

    def session_stop(self):
        with self.lock:
            if self.session is not None:
                self._event({"ev": "stop"})
                self.session = None
            try:
                os.remove(os.path.join(self.sessions_dir, ".active"))
            except OSError:
                pass
        self.sync.sync_now()

    def session_default(self, truth, kind=None):
        """What the next bottles are: defective (with the defect type, if given), good, or not said."""
        with self.lock:
            if self.session is None:
                raise ValueError("no session")
            self.session["default_truth"] = truth if truth in ("defect", "good") else ""
            if kind is not None:
                self.session["default_kind"] = kind if kind in self.kinds else ""
            self._event({"ev": "default", "default_truth": self.session["default_truth"],
                         "default_kind": self.session.get("default_kind", "")})

    def session_bottle(self, bottle):
        """Bottle number given to the next single frames (manual validation)."""
        with self.lock:
            if self.session is None:
                raise ValueError("no session")
            self.session["bottle"] = str(bottle or "")[:20]
            self._event({"ev": "bottle", "bottle": self.session["bottle"]})

    def shot(self):
        """Manual validation: the bottle is placed by hand, ONE frame goes through the judged stations (the
        same code and models as a frame of a PLC cycle) and becomes an entry of the open session."""
        with self.lock:
            if self.session is None:
                raise ValueError("no session open")
            stations = list(self.session["judged"])
            if "shots" not in self.status.get("caps", []):
                return {"ok": False, "note": "the vision service is not connected or is an older version: restart it (scripts/v2.sh restart)"}
            n = self._next()
            keys = [("result", "manual", n, st) for st in stations]
            for k in keys:
                self.waiters[k] = [threading.Event(), None]
        sent = self.link.send({"type": "trigger", "cycle": n, "stations": stations, "mode": "manual", "shots": 1})
        t_end = time.monotonic() + 5.0
        for k in keys:
            if sent:
                self.waiters[k][0].wait(max(0.0, t_end - time.monotonic()))
        with self.lock:
            got = {k[3]: self.waiters.pop(k)[1] for k in keys}
        if not sent or any(r is None for r in got.values()):
            return {"ok": False, "note": "no answer from the vision service"}
        for r in got.values():
            if r["status"] in ("BUSY", "ERR_NOT_READY"):
                return {"ok": False, "note": r.get("note") or r["status"], "status": r["status"]}
        cid = next(iter(got.values()))["id"]
        with self.lock:
            c, e = self.cycles.get(cid), None
            if self.session is not None and c is not None:
                self._session_cycle(c, "shot")
                e = self.session["entries"].get(cid)
        if e is None:
            return {"ok": False, "note": "the session was closed"}
        return {"ok": True, "id": cid, "verdict": e["verdict"], "results": e["results"],
                "infer_ms": max((r.get("frame_ms") or 0.0) for r in e["results"].values())}

    def _session_cycle(self, c, mode="plc"):
        """A PLC cycle (or a single frame taken by hand) while a session is open: one entry, updated as the
        stations answer."""
        s = self.session
        if not any(st in c["results"] for st in s["judged"]):
            return
        results = {st: {k: r.get(k) for k in ("status", "frames", "elapsed_ms", "frame_ms")} for st, r in c["results"].items()}
        v = report.verdict(results, s["judged"])
        e = s["entries"].get(c["id"])
        if e is None:
            e = {"ev": "cycle", "id": c["id"], "t": c["t"], "cycle": c["cycle"], "results": results, "verdict": v,
                 "truth": s["default_truth"], "bottle": "", "void": False,
                 "kind": s.get("default_kind", "") if s["default_truth"] == "defect" else ""}
            if mode == "shot":
                e.update(mode="shot", bottle=s.get("bottle", ""))
            s["entries"][c["id"]] = e
            self._event(e)
            if REC_RE.match(c["id"]):                    # keep the frames of this cycle
                try:
                    os.makedirs(os.path.join(self.data, c["id"]), exist_ok=True)
                    open(os.path.join(self.data, c["id"], ".keep"), "w").close()
                except OSError:
                    pass
        else:
            e.update(results=results, verdict=v)
            self._event({"ev": "set", "id": c["id"], "results": results, "verdict": v})

    def cycle_set(self, cid, fields):
        with self.lock:
            if self.session is None or cid not in self.session["entries"]:
                raise ValueError("cycle not in the open session")
            upd = {}
            if "truth" in fields:
                upd["truth"] = fields["truth"] if fields["truth"] in ("defect", "good") else ""
            if "bottle" in fields:
                upd["bottle"] = str(fields["bottle"])[:20]
            if "kind" in fields:
                upd["kind"] = fields["kind"] if fields["kind"] in self.kinds else ""
            if "void" in fields:
                upd["void"] = bool(fields["void"])
            if "note" in fields:
                upd["note"] = str(fields["note"])[:200]
            self.session["entries"][cid].update(upd)
            self._event(dict(upd, ev="set", id=cid))

    def label(self, cid, station, i, boxes):
        info = {}
        with self.lock:
            e = self.session["entries"].get(cid) if self.session else None
            if e is not None:
                info = {"session": self.session["name"], "bottle": e.get("bottle", ""), "truth": e.get("truth", ""),
                        "verdict": e.get("verdict", "")}
        allowed = set(self.classes.get(station, []))
        for b in boxes:
            if b.get("cls") not in allowed:
                raise ValueError(f"class {b.get('cls')!r} is not a class of the {station} model ({sorted(allowed)})")
        entry = self.ds.save(cid, station, i, boxes, info)
        with self.lock:
            if e is not None and self.session is not None:
                e.setdefault("labels", {})[f"{station}:{int(i)}"] = len(entry["boxes"])
                self._event({"ev": "label", "id": cid, "station": station, "frame": int(i), "n_boxes": len(entry["boxes"])})
                if e.get("mode") == "shot" and cid in self.session["entries"]:
                    e["truth"] = "defect" if entry["boxes"] else "good"
                    self._event({"ev": "set", "id": cid, "truth": e["truth"]})
        return entry

    def unlabel(self, cid, station, i):
        self.ds.remove(cid, station, i)
        with self.lock:
            e = self.session["entries"].get(cid) if self.session else None
            if e is not None:
                e.get("labels", {}).pop(f"{station}:{int(i)}", None)
                self._event({"ev": "unlabel", "id": cid, "station": station, "frame": int(i)})

    def _row(self, e):
        return {"id": e["id"], "t": e.get("t"), "cycle": e.get("cycle"), "results": e.get("results", {}),
                "verdict": e.get("verdict", ""), "truth": e.get("truth", ""), "bottle": e.get("bottle", ""),
                "void": bool(e.get("void")), "mode": e.get("mode", "plc"),
                "kind": e.get("kind", "") if e.get("truth") == "defect" else "", "outcome": report.outcome_of(e),
                "labels": len(e.get("labels", {})), "recorded": os.path.isdir(os.path.join(self.data, e["id"]))}

    def state(self, n=None):
        n = int(n or self.rows)
        with self.lock:
            s = self.session
            out = {"link": self.link.connected, "stations": self.stations_state(), "data_dir": self.data,
                   "sync": dict(self.sync.stats, enabled=self.sync.enabled), "push": dict(self.push_stats), "session": None,
                   "kinds": self.kinds,
                   "recent": [dict(c, verdict=report.verdict(c["results"], list(c["results"])))
                              for c in list(self.cycles.values())[-n:]][::-1]}
            if s is not None:
                rows = list(s["entries"].values())
                out["session"] = {"name": s["name"], "judged": s["judged"], "default_truth": s["default_truth"],
                                  "bottle": s.get("bottle", ""), "default_kind": s.get("default_kind", ""),
                                  "count": len(rows), "summary": report.summarize(rows),
                                  "rows": [self._row(e) for e in rows[-n:]][::-1]}
            return out

    def report(self, name=None):
        with self.lock:
            if name is None and self.session is not None:
                name = self.session["name"]
        if name is None and self.session_names():             # no session open: the one used last
            name = max(self.session_names(), key=lambda n: os.path.getmtime(self._session_path(n)))
        if not name or not NAME_RE.match(name) or not os.path.exists(self._session_path(name)):
            return {"sessions": self.session_names()}
        meta, cycles = report.load_session(self._session_path(name))
        bad = [dict(e, outcome=report.outcome_of(e)) for e in cycles
               if not e.get("void") and report.outcome_of(e) in ("FN", "FP", "ERR")]
        bb = report.by_bottle(cycles)
        return {"name": name, "meta": meta, "summary": report.summarize(cycles), "errors": bad,
                "bottles": report.summarize(bb) if bb else None, "kinds": report.by_kind(cycles),
                "text": report.text(meta, cycles), "sessions": self.session_names()}

    def session_names(self):
        return sorted(f[:-6] for f in os.listdir(self.sessions_dir) if f.endswith(".jsonl"))


@functools.lru_cache(maxsize=48)
def _jpeg(path, mtime):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tobytes()


class Handler(BaseHTTPRequestHandler):
    console = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _guard(self, fn):
        try:
            fn()
        except (ValueError, KeyError, IndexError, FileNotFoundError) as e:
            self._send(400, {"ok": False, "note": f"{type(e).__name__}: {e}"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log.exception("request failed: %s", self.path)
            self._send(500, {"ok": False, "note": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _get(self):
        c, u = self.console, urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            with open(os.path.join(HERE, "console.html"), "rb") as f:      # first state inside the page: no empty first paint
                page = f.read().replace(b"/*STATE0*/null", json.dumps(c.state()).replace("</", "<\\/").encode())
            page = page.replace(b"/*PROD0*/null", json.dumps(c.prod_state()).replace("</", "<\\/").encode())
            return self._send(200, page, "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(200, c.state(q.get("n")))
        if u.path == "/api/cycle":
            return self._send(200, c.cycle_detail(q["id"]))
        if u.path == "/api/report":
            return self._send(200, c.report(q.get("name")))
        if u.path == "/api/capture":
            return self._send(200, c.capture_info())
        if u.path == "/frame":
            path = c.ds.frame_path(q["id"], q["st"], q["i"])
            data = _jpeg(path, os.path.getmtime(path))
            return self._send(200, data, "image/jpeg") if data else self._send(404, {"ok": False})
        if u.path == "/api/prod":
            return self._send(200, c.prod_state())
        if u.path == "/prodimg":
            if q["st"] not in c.cfg["stations"]:
                raise ValueError("unknown station")
            with open(os.path.join(c.live_dir, f"prod_{q['st']}.jpg"), "rb") as f:
                return self._send(200, f.read(), "image/jpeg")
        if u.path == "/live":
            ans = c.snapshot(q["st"], save=False)
            if not ans.get("ok"):
                return self._send(503, ans)
            with open(ans["path"], "rb") as f:
                return self._send(200, f.read(), "image/jpeg")
        self._send(404, {"ok": False, "note": "not found"})

    def _post(self):
        c, u = self.console, urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        b = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if u.path == "/api/capture":
            ans = c.snapshot(b["st"], save=True, full=b.get("full", False))
            return self._send(200, dict(ans, **c.capture_info()))
        if u.path == "/api/manual":
            return self._send(200, c.manual(b["st"], b.get("window_s")))
        if u.path == "/api/session/start":
            c.session_start(b.get("name"), b.get("judged"), b.get("truth"))
        elif u.path == "/api/session/stop":
            c.session_stop()
        elif u.path == "/api/session/default":
            c.session_default(b.get("truth"), b.get("kind"))
        elif u.path == "/api/session/bottle":
            c.session_bottle(b.get("bottle"))
        elif u.path == "/api/push":
            return self._send(200, c.push(b.get("kind"), b.get("ref")))
        elif u.path == "/api/shot":
            return self._send(200, c.shot())
        elif u.path == "/api/cycle/set":
            c.cycle_set(b["id"], b)
        elif u.path == "/api/label":
            return self._send(200, {"ok": True, "label": c.label(b["id"], b["st"], b["i"], b.get("boxes", []))})
        elif u.path == "/api/unlabel":
            c.unlabel(b["id"], b["st"], b["i"])
        elif u.path == "/api/sync":
            c.sync.sync_now()
        elif u.path == "/api/capture/delete":
            c.capture_delete(None if b.get("all") else b["file"])
        elif u.path == "/api/cycle/delete":
            c.cycle_delete(b["id"])
        elif u.path == "/api/session/delete":
            c.session_delete(b.get("name"))
        elif u.path == "/api/prod/reset":
            c.count_reset()
        else:
            return self._send(404, {"ok": False, "note": "not found"})
        self._send(200, {"ok": True})


def main():
    ap = argparse.ArgumentParser(description="BIG400 console (web)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = cfgmod.load(args.config)
    cfgmod.setup_logging(cfg, "console")
    con = Console(cfg)
    con.start()
    Handler.console = con
    srv = ThreadingHTTPServer((cfg["console"]["bind_ip"], int(cfg["console"]["port"])), Handler)
    srv.daemon_threads = True
    log.info("console on http://%s:%d  data in %s", cfg["console"]["bind_ip"], cfg["console"]["port"], con.data)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
