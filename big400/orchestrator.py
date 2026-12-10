#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIG400 orchestrator (v2): Modbus TCP server towards the PLC + cycle state machine.

Same handshake as orchestrator_modbus_deamon_hr.py on registers 40001..40009:

    PLC writes START=1
      -> START consumed, BUSY=1, READY=0, results cleared
      -> trigger sent to the vision service (Unix socket, event driven)
      -> results published in ONE register write together with READY=1 / BUSY=0 / ERROR
    PLC writes ACK=1 (or ack timeout, or a new START)
      -> READY=0, results cleared, back to idle

What changed compared to the file-based version:
  * START and ACK are detected when the PLC write arrives (hook on the register block),
    not by polling every 20 ms.
  * Every trigger/result carries the cycle number: a late answer is discarded, it can
    never be reported as the result of the next bottle.
  * If the vision service is down or a station is not ready the cycle fails at once
    with ERROR (results = 0) instead of waiting for the timeout.
  * This process has no camera/GPU dependency, so it stays alive and keeps answering
    the PLC (heartbeat, status bits) while the vision service restarts.

Run:  python -m big400.orchestrator [--config config/big400.yaml] [--bind-port 5020]
"""
import argparse
import json
import logging
import logging.handlers
import os
import threading
import time

from pymodbus.datastore import ModbusSequentialDataBlock, ModbusServerContext, ModbusSlaveContext
from pymodbus.server.sync import StartTcpServer

from . import config as cfgmod
from . import protocol as P
from .ipc import IpcClient

log = logging.getLogger("big400.orch")


class RegisterBlock(ModbusSequentialDataBlock):
    """Holding registers. PLC writes go through setValues() (pymodbus) and fire the hook;
    the orchestrator uses put()/get(), indexed by 0-based protocol address."""

    def __init__(self, n):
        super().__init__(0, [0] * (n + 1))
        self.on_plc_write = None

    def setValues(self, address, values):
        super().setValues(address, values)
        cb = self.on_plc_write
        if cb is not None:
            cb(address - 1, values if isinstance(values, list) else [values])

    def put(self, idx, values):
        # one slice assignment: the PLC never reads a half-written block
        ModbusSequentialDataBlock.setValues(self, idx + 1, [int(v) & 0xFFFF for v in values])

    def get(self, idx, count=1):
        return ModbusSequentialDataBlock.getValues(self, idx + 1, count)


class Orchestrator:
    def __init__(self, cfg):
        self.cfg = cfg
        oc = cfg["orchestrator"]
        self.stations = [s for s in oc["stations"] if s in P.STATIONS]
        self.cycle_timeout = float(oc["cycle_timeout_s"])
        self.ack_timeout = float(oc["ack_timeout_s"])
        self.status_stale = float(oc["status_stale_s"])

        self.block = RegisterBlock(P.N_REGISTERS)
        self.block.on_plc_write = self._on_plc_write
        self.start_evt = threading.Event()
        self.ack_evt = threading.Event()

        self._lock = threading.Lock()
        self._cycle = 0               # internal cycle number (never wraps during a run)
        self._pending = None          # {"cycle", "expected", "results", "done"}
        self._station_status = {}     # station -> dict from the vision service
        self._status_t = 0.0
        self._loop_t = time.monotonic()

        self.link = IpcClient(cfg["ipc"]["socket"], self._on_vision_msg, on_link=self._on_link)
        self._cycle_log = self._make_cycle_log()

    # ------------------------------------------------------------------ logging
    def _make_cycle_log(self):
        lg = logging.getLogger("big400.cycles")
        lg.propagate = False
        try:
            d = cfgmod.resolve(self.cfg["log_dir"])
            os.makedirs(d, exist_ok=True)
            h = logging.handlers.RotatingFileHandler(os.path.join(d, "cycles.jsonl"), maxBytes=20_000_000, backupCount=5)
            h.setFormatter(logging.Formatter("%(message)s"))
            lg.addHandler(h)
            lg.setLevel(logging.INFO)
        except OSError:
            lg.addHandler(logging.NullHandler())
        return lg

    # ------------------------------------------------------------------ PLC side
    def _on_plc_write(self, idx, values):
        """Runs in the Modbus handler thread: only set events."""
        for i, v in enumerate(values):
            reg = idx + i
            if v == 1 and reg == P.HR_START:
                self.start_evt.set()
                self.ack_evt.set()        # a new START also ends the wait for ACK
            elif v == 1 and reg == P.HR_ACK:
                self.ack_evt.set()

    def serve_modbus(self, ip, port):
        store = ModbusSlaveContext(di=ModbusSequentialDataBlock(0, [0] * 2), co=ModbusSequentialDataBlock(0, [0] * 2),
                                   hr=self.block, ir=ModbusSequentialDataBlock(0, [0] * 2))
        context = ModbusServerContext(slaves=store, single=True)

        def _run():
            try:
                StartTcpServer(context=context, address=(ip, port), allow_reuse_address=True)
            except Exception:
                log.exception("Modbus server stopped")
            os._exit(1)      # without the Modbus server this process is useless: let systemd restart it

        threading.Thread(target=_run, name="modbus", daemon=True).start()
        log.info("Modbus TCP server on %s:%d  (HR 40001..40009 original map, 40010..40022 extension)", ip, port)

    # ------------------------------------------------------------------ vision side
    def _on_link(self, up):
        if not up:
            with self._lock:
                self._station_status = {}

    def _on_vision_msg(self, msg):
        t = msg.get("type")
        if t == "result":
            if msg.get("mode", "plc") != "plc":       # manual inference started from the console: not ours
                return
            with self._lock:
                p = self._pending
                if p is None or msg.get("cycle") != p["cycle"] or msg.get("station") not in p["expected"]:
                    log.warning("late/unknown result discarded: %s", msg)
                    return
                p["results"][msg["station"]] = msg
                if len(p["results"]) == len(p["expected"]):
                    p["done"].set()
        elif t == "status":
            with self._lock:
                self._station_status = msg.get("stations", {})
                self._status_t = time.monotonic()

    def _sys_status(self):
        st = 0
        if self.link.connected:
            st |= P.ST_VISION_LINK
        with self._lock:
            fresh = (time.monotonic() - self._status_t) < self.status_stale
            ready = [s for s in self.stations if fresh and self._station_status.get(s, {}).get("ready")]
        for s in ready:
            st |= P.READY_BIT[s]
        if self.link.connected and len(ready) == len(self.stations):
            st |= P.ST_ALL_READY
        return st

    def _heartbeat_loop(self):
        hb = 0
        self.block.put(P.HR_PROTOCOL_VERSION, [P.PROTOCOL_VERSION])
        while True:
            hb = (hb + 1) & 0xFFFF
            self.block.put(P.HR_HEARTBEAT, [hb, self._sys_status()])
            if hb % 10 == 0 and (time.monotonic() - self._loop_t) < 5.0 + self.cycle_timeout + self.ack_timeout:
                cfgmod.sd_notify("WATCHDOG=1")
            time.sleep(0.1)

    # ------------------------------------------------------------------ cycle
    def _run_cycle(self):
        t0 = time.monotonic()
        self._cycle += 1
        cyc = self._cycle
        cycle_id_in = self.block.get(P.HR_CYCLE_ID_IN)[0]

        # begin: ACK=0, BUSY=1, READY=0, ERROR=0, results=0, ERR_CODE=0 in one write, then consume START
        self.block.put(P.HR_ACK, [0, 1, 0, 0, 0, 0, 0, P.ERR_NONE])
        self.block.put(P.HR_START, [0])
        self.start_evt.clear()
        self.ack_evt.clear()

        results = {}
        codes = {}
        if not self.link.connected:
            codes = {s: P.SC_NO_LINK for s in self.stations}
        else:
            done = threading.Event()
            with self._lock:
                self._pending = {"cycle": cyc, "expected": set(self.stations), "results": results, "done": done}
            if self.link.send({"type": "trigger", "cycle": cyc, "stations": self.stations}):
                done.wait(self.cycle_timeout)
            with self._lock:
                self._pending = None
                results = dict(results)
            for s in self.stations:
                r = results.get(s)
                if r is None:
                    codes[s] = P.SC_TIMEOUT if self.link.connected else P.SC_NO_LINK
                else:
                    codes[s] = P.STATUS_TO_CODE.get(r.get("status"), P.SC_INFERENCE)

        res = {s: P.STATUS_TO_RESULT.get(results.get(s, {}).get("status"), P.RES_UNK) for s in P.STATIONS}
        errs = {P.CODE_TO_ERR[c] for c in codes.values() if c in P.CODE_TO_ERR}
        err_code = next((e for e in P.ERR_PRIORITY if e in errs), P.ERR_NONE)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # extension first, then the original block: results + READY/BUSY/ERROR in ONE write
        self.block.put(P.HR_CYCLE_COUNT, [cyc])
        self.block.put(P.HR_CYCLE_ID_ECHO, [cycle_id_in, min(int(elapsed_ms), 0xFFFF)]
                       + [min(int(results.get(s, {}).get("frames", 0)), 0xFFFF) for s in P.STATIONS]
                       + [codes.get(s, P.SC_NONE) for s in P.STATIONS])
        self.block.put(P.HR_BUSY, [0, 1, 1 if err_code else 0, res["lip"], res["body"], res["body_cl"], err_code])

        detail = {s: {"status": results.get(s, {}).get("status", f"code{codes.get(s)}"),
                      "frames": results.get(s, {}).get("frames", 0),
                      "ms": results.get(s, {}).get("elapsed_ms")} for s in self.stations}
        log.info("cycle %d: %.0f ms  %s%s", cyc, elapsed_ms,
                 "  ".join(f"{s}={d['status']}({d['frames']}f)" for s, d in detail.items()),
                 f"  ERR_CODE={err_code}" if err_code else "")
        self._cycle_log.info(json.dumps({"t": round(time.time(), 3), "cycle": cyc, "plc_id": cycle_id_in,
                                         "ms": round(elapsed_ms, 1), "err_code": err_code, "stations": detail}))

        # wait for ACK, a new START (implicit ACK) or the ack timeout, then reset like the original
        t_ack = time.monotonic()
        while True:
            if self.block.get(P.HR_ACK)[0] == 1 or self.block.get(P.HR_START)[0] == 1:
                break
            remaining = self.ack_timeout - (time.monotonic() - t_ack)
            if remaining <= 0:
                break
            self.ack_evt.wait(min(remaining, 0.05))
            self.ack_evt.clear()
        self.block.put(P.HR_ACK, [0, 0, 0, 0, 0, 0, 0, P.ERR_NONE])

    def run(self):
        self.link.start()
        threading.Thread(target=self._heartbeat_loop, name="heartbeat", daemon=True).start()
        cfgmod.sd_notify("READY=1")
        log.info("ready: stations=%s cycle_timeout=%.1fs ack_timeout=%.1fs", self.stations, self.cycle_timeout, self.ack_timeout)
        while True:
            self._loop_t = time.monotonic()
            self.start_evt.wait(0.05)          # event driven; the 50 ms timeout is only a safety net
            if self.block.get(P.HR_START)[0] == 1:
                self._run_cycle()


def main():
    ap = argparse.ArgumentParser(description="BIG400 orchestrator (Modbus TCP server + cycle state machine)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--bind-ip", default=None, help="override orchestrator.bind_ip")
    ap.add_argument("--bind-port", type=int, default=None, help="override orchestrator.bind_port")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    cfgmod.setup_logging(cfg, "orchestrator")
    oc = cfg["orchestrator"]
    orch = Orchestrator(cfg)
    orch.serve_modbus(args.bind_ip or oc["bind_ip"], args.bind_port or oc["bind_port"])
    try:
        orch.run()
    except KeyboardInterrupt:
        log.info("stopping")


if __name__ == "__main__":
    main()
