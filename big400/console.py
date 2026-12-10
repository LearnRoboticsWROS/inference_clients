#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIG400 console: a web page for capture, manual inference, validation and labelling.

    http://<jetson>:8080        (port: console.port in config/big400.yaml)

It is a client of the vision service (same Unix socket as the orchestrator) and never
touches the cameras or the PLC itself:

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
        self.cycles = collections.OrderedDict()        # recent cycles seen on the link, by id
        self.waiters = {}
        self.session = None
        self._seq = 0
        self._snap_locks = collections.defaultdict(threading.Lock)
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
                return [c for c in json.load(f)["classes"] if not c.startswith("background")]
        except (OSError, KeyError, ValueError):
            return ["crack"]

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
                self.status, self.status_t = msg, time.monotonic()
            elif t == "snapshot":
                self._deliver(("snap", msg.get("req")), msg)
            elif t == "result":
                cid = msg.get("rec") or f"norec/{msg.get('cycle')}"
                c = self.cycles.setdefault(cid, {"id": cid, "cycle": msg.get("cycle"), "mode": msg.get("mode", "plc"),
                                                 "t": round(time.time(), 1), "results": {}, "recorded": []})
                c["results"][msg["station"]] = {k: msg.get(k) for k in ("status", "frames", "elapsed_ms", "frame_ms", "note")}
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
                        "default_truth": meta.get("default_truth", ""),
                        "entries": collections.OrderedDict((c["id"], c) for c in cycles)}

    def session_start(self, name, judged, truth):
        if not NAME_RE.match(name or ""):
            raise ValueError("session name: letters, digits, - and _ only")
        judged = [s for s in (judged or self.cfg["console"]["judged"]) if s in self.cfg["stations"]] or ["lip"]
        with self.lock:
            new = not os.path.exists(self._session_path(name))
            self.session = {"name": name, "path": self._session_path(name), "judged": judged,
                            "default_truth": truth or "", "entries": collections.OrderedDict()}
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

    def session_default(self, truth):
        with self.lock:
            if self.session is None:
                raise ValueError("no session")
            self.session["default_truth"] = truth if truth in ("defect", "good") else ""
            self._event({"ev": "default", "default_truth": self.session["default_truth"]})

    def _session_cycle(self, c):
        """A PLC cycle while a session is open: one entry per bottle, updated as the stations answer."""
        s = self.session
        if not any(st in c["results"] for st in s["judged"]):
            return
        results = {st: {k: r.get(k) for k in ("status", "frames", "elapsed_ms")} for st, r in c["results"].items()}
        v = report.verdict(results, s["judged"])
        e = s["entries"].get(c["id"])
        if e is None:
            e = {"ev": "cycle", "id": c["id"], "t": c["t"], "cycle": c["cycle"], "results": results, "verdict": v,
                 "truth": s["default_truth"], "bottle": "", "void": False}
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
                "void": bool(e.get("void")), "outcome": report.outcome(e.get("verdict"), e.get("truth")),
                "labels": len(e.get("labels", {})), "recorded": os.path.isdir(os.path.join(self.data, e["id"]))}

    def state(self, n=60):
        with self.lock:
            s = self.session
            out = {"link": self.link.connected, "stations": self.stations_state(), "data_dir": self.data,
                   "sync": dict(self.sync.stats, enabled=self.sync.enabled), "session": None,
                   "recent": [dict(c, verdict=report.verdict(c["results"], list(c["results"])))
                              for c in list(self.cycles.values())[-n:]][::-1]}
            if s is not None:
                rows = list(s["entries"].values())
                out["session"] = {"name": s["name"], "judged": s["judged"], "default_truth": s["default_truth"],
                                  "count": len(rows), "summary": report.summarize(rows),
                                  "rows": [self._row(e) for e in rows[-n:]][::-1]}
            return out

    def report(self, name=None):
        with self.lock:
            if name is None and self.session is not None:
                name = self.session["name"]
        if not name or not NAME_RE.match(name) or not os.path.exists(self._session_path(name)):
            return {"sessions": self.session_names()}
        meta, cycles = report.load_session(self._session_path(name))
        bad = [dict(e, outcome=report.outcome(e.get("verdict"), e.get("truth"))) for e in cycles
               if not e.get("void") and report.outcome(e.get("verdict"), e.get("truth")) in ("FN", "FP", "ERR")]
        return {"name": name, "meta": meta, "summary": report.summarize(cycles), "errors": bad,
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
            return self._send(200, page, "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(200, c.state(int(q.get("n", 60))))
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
            c.session_default(b.get("truth"))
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
