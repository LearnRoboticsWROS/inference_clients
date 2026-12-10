#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIG400 vision service (v2): cameras + inference + S3 upload in one process.

    orchestrator --trigger--> [ station thread per camera ] --result--> orchestrator
                                   |            |
                              GPU thread     uploader thread

It listens on a Unix socket for triggers from the orchestrator, runs the stations
in parallel and answers each with OK / NOK / error before the station deadline.
A status message is broadcast twice per second so that the orchestrator (and the
PLC, through register 40011) knows which stations are ready.

Run:  python -m big400.vision [--config config/big400.yaml] [--stations lip,body]
"""
import argparse
import logging
import os
import signal
import threading
import time

from . import config as cfgmod
from . import protocol as P
from .ipc import IpcServer
from .recorder import Recorder
from .stations import make_station
from .uploader import Uploader

log = logging.getLogger("big400.vision")


class VisionService:
    def __init__(self, cfg, only=None):
        self.cfg = cfg
        self.uploader = Uploader(cfg)
        self.ipc = IpcServer(cfg["ipc"]["socket"], self._on_message)
        self.recorder = Recorder(cfg, self.ipc.broadcast)
        names = [n for n, s in cfg["stations"].items() if s["enabled"] and (not only or n in only)]
        self.stations = {n: make_station(n, cfg, self.uploader, self.ipc.broadcast, self.recorder) for n in names}
        self._stop = threading.Event()

    def _on_message(self, msg):
        kind = msg.get("type")
        if kind == "snapshot":                      # console: one frame of a camera to a file
            st = self.stations.get(msg.get("station"))
            path = os.path.realpath(str(msg.get("path", "")))
            allowed = [os.path.realpath(self.recorder.root), os.path.realpath(self.cfg["preview"]["dir"])]
            if st is not None and any(path.startswith(a + os.sep) for a in allowed):
                st.request_snapshot(dict(msg, path=path))
            else:
                self.ipc.broadcast({"type": "snapshot", "req": msg.get("req"), "station": msg.get("station"),
                                    "ok": False, "note": "unknown station or path not allowed"})
            return
        if kind != "trigger":
            return
        cycle = msg.get("cycle")
        mode = "manual" if msg.get("mode") == "manual" else "plc"
        rec = self.recorder.new_cycle(cycle, mode)      # one identifier for all the stations of this cycle
        for name in msg.get("stations", []):
            st = self.stations.get(name)
            if st is None:
                self.ipc.broadcast({"type": "result", "cycle": cycle, "station": name, "status": P.S_ERR_NOT_READY,
                                    "frames": 0, "elapsed_ms": 0.0, "note": "station not configured",
                                    "mode": mode, "rec": rec})
            else:
                st.trigger(cycle, mode, rec, self.recorder.wants(name, mode), msg.get("window_s"), msg.get("shots"))

    def status(self):
        return {"type": "status", "stations": {n: s.snapshot() for n, s in self.stations.items()},
                "upload": self.uploader.stats, "record": self.recorder.stats, "caps": ["shots"]}

    def run(self):
        self.uploader.start()
        self.recorder.start()
        self.ipc.start()
        for st in self.stations.values():
            st.start()
        cfgmod.sd_notify("READY=1")
        log.info("vision service up: stations=%s socket=%s", list(self.stations), self.cfg["ipc"]["socket"])
        all_ready_logged = False
        while not self._stop.is_set():
            self.ipc.broadcast(self.status())
            now = time.monotonic()
            # a station thread is alive if it looped recently (window + margin) - feeds the systemd watchdog
            alive = all(s.is_alive() and now - s.alive_t < 120.0 for s in self.stations.values())
            if alive:
                cfgmod.sd_notify("WATCHDOG=1")
            ready = all(s.ready for s in self.stations.values())
            if ready and not all_ready_logged:
                log.info("ALL STATIONS READY")
            all_ready_logged = ready
            self._stop.wait(0.5)
        log.info("stopping: closing cameras")
        for st in self.stations.values():
            st.stop()
        for st in self.stations.values():
            st.join(timeout=5.0)
        self.ipc.close()

    def stop(self, *_):
        self._stop.set()


def main():
    ap = argparse.ArgumentParser(description="BIG400 vision service")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stations", default=None, help="comma separated subset, e.g. lip,body (default: all enabled)")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    cfgmod.setup_logging(cfg, "vision")
    svc = VisionService(cfg, only=set(args.stations.split(",")) if args.stations else None)
    signal.signal(signal.SIGTERM, svc.stop)
    signal.signal(signal.SIGINT, svc.stop)
    svc.run()


if __name__ == "__main__":
    main()
