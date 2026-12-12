#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end test of the v2 stack without cameras, GPU or PLC.

Real orchestrator + real vision service + real Modbus/Unix-socket links; only the
camera (ReplayCamera on a synthetic image) and the models (fakes with programmable
latency / answers / failures) are simulated. It checks the behaviour the PLC relies on:

    .venv-edge/bin/python tests/test_stack.py

Exit code 0 = all checks passed.
"""
import os
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pymodbus.client.sync import ModbusTcpClient          # noqa: E402

from big400 import config as cfgmod                        # noqa: E402
from big400 import protocol as P                           # noqa: E402
from big400 import stations                                # noqa: E402
from big400.models import InferenceError                   # noqa: E402
from big400.orchestrator import Orchestrator               # noqa: E402
from big400.vision import VisionService                    # noqa: E402

WINDOW = 0.5
PORT = 15020


class FakeDetector:
    def __init__(self):
        self.latency, self.preds, self.fail = 0.02, [], False
        self.script = []                                    # answers of the next frames, before going back to preds

    def detect(self, img, timeout_s=None):
        time.sleep(self.latency)
        if self.fail:
            raise InferenceError("simulated inference failure")
        if self.script:
            return list(self.script.pop(0))
        return list(self.preds)

    def warmup(self):
        pass


class FakeClassifier:
    def __init__(self):
        self.latency, self.answer = 0.02, ("OK", 0.9)

    def classify(self, img, timeout_s=None):
        time.sleep(self.latency)
        return self.answer

    def warmup(self):
        pass


FAKES = {"lip_det": FakeDetector(), "lip_cla": FakeClassifier(), "body": FakeDetector(), "body_cl": FakeDetector()}
stations.get_model = lambda name, cfg: FAKES[name]

DEFECT = {"x": 100.0, "y": 100.0, "width": 40.0, "height": 40.0, "confidence": 0.95, "class": "too_dirty"}
LOGO = dict(DEFECT, **{"class": "logo_front"})
CRACK = dict(DEFECT, **{"class": "crack"})

failures = []


def check(name, cond, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def cycle(cli, ack=True):
    cli.write_register(P.HR_CYCLE_ID_IN, 77, unit=1)
    t0 = time.monotonic()
    cli.write_register(P.HR_START, 1, unit=1)
    while True:
        r = cli.read_holding_registers(0, 22, unit=1).registers
        if r[P.HR_READY] == 1:
            break
        if time.monotonic() - t0 > 6:
            raise RuntimeError("no READY within 6 s")
        time.sleep(0.003)
    ms = (time.monotonic() - t0) * 1000
    if ack:
        cli.write_register(P.HR_ACK, 1, unit=1)
        while cli.read_holding_registers(P.HR_READY, 1, unit=1).registers[0] == 1:
            time.sleep(0.003)
    return r, ms


def reset_fakes():
    for f in FAKES.values():
        f.latency, f.fail = 0.02, False
    for k in ("lip_det", "body", "body_cl"):
        FAKES[k].preds = []
        FAKES[k].script = []
    FAKES["lip_cla"].answer = ("OK", 0.9)


def main():
    tmp = tempfile.mkdtemp(prefix="big400_test_")
    cv2.imwrite(os.path.join(tmp, "frame.png"), np.full((600, 800), 90, np.uint8))
    cam = {"replay": os.path.join(tmp, "frame.png"), "fps": 50.0}
    model = lambda task: {"task": task, "backend": "roboflow_http", "model_id": "fake/1"}   # noqa: E731
    cfg_dict = {
        "log_dir": tmp, "ipc": {"socket": os.path.join(tmp, "vision.sock")},
        "orchestrator": {"bind_ip": "127.0.0.1", "bind_port": PORT, "cycle_timeout_s": 1.5, "ack_timeout_s": 0.3},
        "upload": {"enabled": False}, "preview": {"enabled": False},
        "models": {"lip_det": model("detect"), "lip_cla": model("classify"), "body": model("detect"), "body_cl": model("detect")},
        "stations": {
            "lip": {"type": "lip_cascade", "camera": cam, "window_s": WINDOW, "detector": "lip_det", "classifier": "lip_cla"},
            "body": {"type": "detect", "camera": cam, "window_s": WINDOW, "detector": "body", "threshold": 0.72,
                     "class_thresholds": {"objets_inside": 0.5}, "ok_classes": ["logo", "logo_front"],
                     "capture_start_s": 0.05, "capture_stop_s": WINDOW * 0.6},     # this station uses the frame queue
            "body_cl": {"type": "detect", "camera": cam, "window_s": WINDOW, "detector": "body_cl", "threshold": 0.6,
                        "min_defect_frames": 2, "ok_classes": ["logo", "logo_front"]},
        },
    }
    path = os.path.join(tmp, "cfg.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg_dict, f)
    cfg = cfgmod.load(path)

    orch = Orchestrator(cfg)
    orch.serve_modbus("127.0.0.1", PORT)
    threading.Thread(target=orch.run, daemon=True).start()
    time.sleep(0.5)
    cli = ModbusTcpClient("127.0.0.1", port=PORT, timeout=2)
    assert cli.connect()

    print("1. vision service not running")
    r, ms = cycle(cli)
    check("fails at once with ERROR, results UNK", r[P.HR_ERROR] == 1 and r[P.HR_ERR_CODE] == P.ERR_CLIENT
          and r[P.HR_LIP:P.HR_BODY_CL + 1] == [0, 0, 0] and ms < 100, f"{ms:.0f} ms")

    svc = VisionService(cfg)
    threading.Thread(target=svc.run, daemon=True).start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10:
        if cli.read_holding_registers(P.HR_SYS_STATUS, 1, unit=1).registers[0] & P.ST_ALL_READY:
            break
        time.sleep(0.05)
    check("status bits report ALL_READY", cli.read_holding_registers(P.HR_SYS_STATUS, 1, unit=1).registers[0] == 0x1F)

    print("2. good bottles")
    reset_fakes()
    lat = []
    for _ in range(3):
        r, ms = cycle(cli)
        lat.append(ms)
    check("all OK, no error", r[P.HR_LIP:P.HR_BODY_CL + 1] == [1, 1, 1] and r[P.HR_ERROR] == 0, str(r[:9]))
    check("answer arrives at the window deadline, not later", max(lat) < WINDOW * 1000 + 60, f"max {max(lat):.0f} ms, window {WINDOW * 1000:.0f}")
    check("frames counted and cycle id echoed", min(r[P.HR_FRAMES_LIP:P.HR_FRAMES_BODY_CL + 1]) >= 5 and r[P.HR_CYCLE_ID_ECHO] == 77,
          f"frames={r[P.HR_FRAMES_LIP:P.HR_FRAMES_BODY_CL + 1]}")

    print("3. defects")
    FAKES["body"].preds = [DEFECT]
    r, ms = cycle(cli)
    check("body defect -> BODY=NOK, others OK", r[P.HR_LIP:P.HR_BODY_CL + 1] == [1, 2, 1] and r[P.HR_ERROR] == 0)
    FAKES["body"].preds = [LOGO]
    r, _ = cycle(cli)
    check("logo is not a defect", r[P.HR_BODY] == 1)
    FAKES["body"].preds = [dict(DEFECT, confidence=0.5)]
    r, _ = cycle(cli)
    check("defect below threshold is not a defect", r[P.HR_BODY] == 1)
    FAKES["body"].preds = [dict(DEFECT, confidence=0.55, **{"class": "objets_inside"})]
    r, _ = cycle(cli)
    check("class with its own lower threshold is a defect", r[P.HR_BODY] == 2)
    FAKES["body"].preds = []
    FAKES["body_cl"].script = [[DEFECT]]
    r, _ = cycle(cli)
    check("defect in one frame only, station asks for two -> OK", r[P.HR_BODY_CL] == 1, str(r[:9]))
    FAKES["body_cl"].script = [[DEFECT], [], [DEFECT]]
    r, _ = cycle(cli)
    check("defect in two frames of the turn -> NOK", r[P.HR_BODY_CL] == 2, str(r[:9]))
    FAKES["body"].preds = [DEFECT]
    FAKES["body_cl"].preds = [DEFECT]
    FAKES["lip_det"].preds = [CRACK]
    FAKES["lip_cla"].answer = ("NOK", 0.9)
    r, ms = cycle(cli)
    check("all three NOK and early answer", r[P.HR_LIP:P.HR_BODY_CL + 1] == [2, 2, 2] and ms < WINDOW * 500, f"{ms:.0f} ms")
    FAKES["lip_cla"].answer = ("OK", 0.9)
    FAKES["body"].preds, FAKES["body_cl"].preds = [], []
    r, _ = cycle(cli)
    check("lip candidate rejected by the classifier -> LIP=OK", r[P.HR_LIP] == 1)
    FAKES["lip_cla"].answer = ("NOK", 0.4)
    r, _ = cycle(cli)
    check("lip NOK below cla_nok_th -> LIP=OK", r[P.HR_LIP] == 1)

    print("4. inference failing on one station")
    reset_fakes()
    FAKES["body"].fail = True
    r, ms = cycle(cli)
    check("never OK: BODY=UNK, ERROR=1, ERR_CODE=4 (inference)", r[P.HR_BODY] == 0 and r[P.HR_ERROR] == 1 and r[P.HR_ERR_CODE] == P.ERR_INFER
          and r[P.HR_CODE_BODY] == P.SC_INFERENCE, str(r[:9]))
    check("the other stations still answer", r[P.HR_LIP] == 1 and r[P.HR_BODY_CL] == 1)

    print("5. inference slower than the window")
    reset_fakes()
    FAKES["body_cl"].latency = WINDOW * 3
    time.sleep(WINDOW * 3)
    svc.stations["body_cl"]._est = 0.02          # the station believed it was fast
    r, ms = cycle(cli)
    check("no late answer: cycle closed by the orchestrator timeout at most", ms < 1500 + 100, f"{ms:.0f} ms")
    check("slow station reported as error, not OK", r[P.HR_BODY_CL] == 0 and r[P.HR_ERROR] == 1, str(r[:9]))
    time.sleep(WINDOW * 3)
    r, ms = cycle(cli)
    check("next cycle: station knows it is slow and answers on time with an error", r[P.HR_BODY_CL] == 0 and ms < WINDOW * 1000 + 100,
          f"{ms:.0f} ms")
    reset_fakes()
    time.sleep(WINDOW * 3 + 0.2)
    svc.stations["body_cl"]._est = 0.02
    r, ms = cycle(cli)
    check("a late answer of the previous cycle is never used: back to OK in sync", r[P.HR_LIP:P.HR_BODY_CL + 1] == [1, 1, 1], str(r[:9]))

    print("6. camera stops delivering frames")
    real_grab = svc.stations["lip"].cam.grab
    svc.stations["lip"].cam.grab = lambda timeout_ms=200: (time.sleep(timeout_ms / 1000.0), None)[1]
    r, ms = cycle(cli)
    check("never OK: LIP=UNK, ERROR=1, ERR_CODE=3 (client)", r[P.HR_LIP] == 0 and r[P.HR_ERROR] == 1 and r[P.HR_ERR_CODE] == P.ERR_CLIENT
          and r[P.HR_CODE_LIP] == P.SC_CAMERA, str(r[:9]))
    st = cli.read_holding_registers(P.HR_SYS_STATUS, 1, unit=1).registers[0]
    r, ms = cycle(cli)
    check("while the camera is down the cycle fails at once for that station", r[P.HR_LIP] == 0 and r[P.HR_CODE_LIP] in (P.SC_NOT_READY, P.SC_CAMERA))
    svc.stations["lip"].cam.grab = real_grab
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10 and not svc.stations["lip"].ready:
        time.sleep(0.1)
    r, _ = cycle(cli)
    check("camera back -> station recovers by itself", r[P.HR_LIP:P.HR_BODY_CL + 1] == [1, 1, 1] and r[P.HR_ERROR] == 0, str(r[:9]))

    print("7. PLC does not ACK / starts the next cycle directly")
    r, ms = cycle(cli, ack=False)
    time.sleep(0.05)
    r2, ms2 = cycle(cli, ack=False)
    check("a new START works without ACK", r2[P.HR_LIP:P.HR_BODY_CL + 1] == [1, 1, 1], f"{ms2:.0f} ms")
    time.sleep(0.6)
    r3 = cli.read_holding_registers(0, 9, unit=1).registers
    check("results cleared after the ack timeout", r3[P.HR_READY] == 0 and r3[P.HR_LIP:P.HR_BODY_CL + 1] == [0, 0, 0])

    print("8. heartbeat")
    a = cli.read_holding_registers(P.HR_HEARTBEAT, 1, unit=1).registers[0]
    time.sleep(0.5)
    b = cli.read_holding_registers(P.HR_HEARTBEAT, 1, unit=1).registers[0]
    check("heartbeat register advances", 3 <= (b - a) % 65536 <= 7, f"+{(b - a) % 65536} in 0.5 s")

    cli.close()
    svc.stop()
    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
