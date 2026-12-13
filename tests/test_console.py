#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Console and recorder test without cameras, GPU or PLC (fake models, replay camera).

    .venv-edge/bin/python tests/test_console.py        exit code 0 = all checks passed
"""
import glob
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from big400 import config as cfgmod, report, stations          # noqa: E402
from big400.console import Console, Handler                    # noqa: E402
from big400.ipc import IpcClient                               # noqa: E402
from big400.vision import VisionService                        # noqa: E402
from http.server import ThreadingHTTPServer                    # noqa: E402

PORT = 18080
CRACK = {"x": 100.0, "y": 100.0, "width": 40.0, "height": 40.0, "confidence": 0.9, "class": "crack"}


class Det:
    preds = []

    def detect(self, img, timeout_s=None):
        time.sleep(0.02)
        return list(self.preds)

    def warmup(self):
        pass


class Cla:
    answer = ("OK", 0.9)

    def classify(self, img, timeout_s=None):
        time.sleep(0.01)
        return self.answer

    def warmup(self):
        pass


FAKES = {"lip_det": Det(), "lip_cla": Cla(), "body": Det()}
stations.get_model = lambda name, cfg: FAKES[name]
failures = []


def check(name, cond, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def http(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = r.read()
    return json.loads(data) if r.headers["Content-Type"].startswith("application/json") else data


def main():
    tmp = tempfile.mkdtemp(prefix="big400_console_")
    cv2.imwrite(os.path.join(tmp, "frame.png"), np.random.default_rng(0).integers(0, 255, (600, 800), np.uint8))
    cam = {"replay": os.path.join(tmp, "frame.png"), "fps": 40.0}
    model = lambda task: {"task": task, "backend": "roboflow_http", "model_id": "fake/1"}      # noqa: E731
    cfg_dict = {
        "log_dir": tmp, "data_dir": os.path.join(tmp, "data"), "ipc": {"socket": os.path.join(tmp, "vision.sock")},
        "upload": {"enabled": False}, "preview": {"enabled": True, "dir": os.path.join(tmp, "shm")},
        "record": {"enabled": True, "stations": ["lip", "body"], "every": {"body": 2}}, "console": {"port": PORT, "bind_ip": "127.0.0.1"},
        "orchestrator": {"cycle_timeout_s": 1.5},
        "models": {"lip_det": model("detect"), "lip_cla": model("classify"), "body": model("detect")},
        "stations": {"lip": {"type": "lip_cascade", "camera": cam, "window_s": 0.4, "detector": "lip_det", "classifier": "lip_cla"},
                     "body": {"type": "detect", "camera": cam, "window_s": 0.4, "detector": "body", "threshold": 0.7}},
    }
    with open(os.path.join(tmp, "cfg.yaml"), "w") as f:
        yaml.safe_dump(cfg_dict, f)
    cfg = cfgmod.load(os.path.join(tmp, "cfg.yaml"))
    svc = VisionService(cfg)
    threading.Thread(target=svc.run, daemon=True).start()
    con = Console(cfg)
    con.start()
    Handler.console = con
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    plc = IpcClient(cfg["ipc"]["socket"], lambda m: None)          # stands for the orchestrator
    plc.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10 and not all(s["ready"] for s in http("/api/state")["stations"].values()):
        time.sleep(0.1)
    data = cfg_dict["data_dir"]

    print("1. page, live view, capture")
    check("page served", b"BIG400" in http("/"))
    check("live frame is a JPEG", http("/live?st=lip")[:2] == b"\xff\xd8")
    r = http("/api/capture", {"st": "lip", "full": True})
    check("photo saved on disk", r["ok"] and r["count"] == 1 and len(glob.glob(f"{data}/capture/*/lip_*_full.png")) == 1, str(r.get("note")))

    print("2. manual inference")
    FAKES["lip_det"].preds, FAKES["lip_cla"].answer = [CRACK], ("NOK", 0.93)
    r = http("/api/manual", {"st": "lip", "window_s": 0.5})
    d = http("/api/cycle?id=" + r["id"])["stations"]["lip"]
    check("window not cut at the first defect, all frames recorded", r["ok"] and r["status"] == "NOK" and len(d["frames"]) == r["frames"] >= 5,
          f"{r.get('frames')} frames")
    check("per-photo defects with class and confidence", d["frames"][0]["defects"] == [{"class": "crack", "confidence": 0.9, "cla_conf": 0.93}])
    check("raw + annotated images on disk", len(glob.glob(f"{data}/{r['id']}/lip/f*.png")) == len(d["frames"])
          == len(glob.glob(f"{data}/{r['id']}/lip/annotated/f*.jpg")))
    check("frame served to the browser", http(f"/frame?id={r['id']}&st=lip&i=0")[:2] == b"\xff\xd8")
    time.sleep(0.3)
    p = http("/api/prod")
    check("production view: picture of the cycle, answer of the station, manual cycle not counted",
          p["stations"]["lip"]["img_t"] > 0 and http("/prodimg?st=lip")[:2] == b"\xff\xd8" and not p["busy"]
          and p["stations"]["lip"]["last"]["status"] == "NOK" and p["last"]["mode"] == "manual" and p["count"]["total"] == 0, str(p))

    print("3. validation session")
    http("/api/session/start", {"name": "t1", "truth": "defect"})
    http("/api/session/default", {"truth": "defect", "kind": "crack"})

    def plc_cycle(n):
        plc.send({"type": "trigger", "cycle": n, "stations": ["lip", "body"]})
        time.sleep(0.9)
        return http("/api/state")["session"]["rows"][0]

    row = plc_cycle(1)
    check("defective bottle answered NOK -> TP", row["outcome"] == "TP" and row["results"]["body"]["status"] == "OK", str(row))
    time.sleep(1.2)                                   # two stations of three were triggered: counted 1.5 s after the answer
    p = http("/api/prod")
    check("production view: the PLC cycle is counted once as rejected",
          p["count"]["total"] == 1 and p["count"]["nok"] == 1 and p["last"]["verdict"] == "NOK" and p["last"]["mode"] == "plc"
          and p["recent"][-1]["verdict"] == "NOK" and http("/api/prod")["count"]["total"] == 1, str(p["count"]))
    http("/api/prod/reset", {})
    check("production view: counters reset", http("/api/prod")["count"]["total"] == 0)
    FAKES["lip_cla"].answer = ("OK", 0.8)
    miss = plc_cycle(2)
    check("defective bottle answered OK -> FN", miss["outcome"] == "FN")
    http("/api/session/default", {"truth": "good"})
    FAKES["lip_cla"].answer = ("NOK", 0.9)
    fp = plc_cycle(3)
    check("good bottle answered NOK -> FP", fp["outcome"] == "FP")
    FAKES["lip_det"].preds = []
    plc_cycle(4)
    http("/api/cycle/set", {"id": fp["id"], "bottle": "17"})
    s = http("/api/state")["session"]["summary"]
    check("counts", (s["TP"], s["FN"], s["FP"], s["TN"]) == (1, 1, 1, 1), str(s))
    check("frames of session cycles are kept", os.path.exists(f"{data}/{miss['id']}/.keep")
          and os.path.exists(f"{data}/{miss['id']}/lip/cycle.json"))
    nb = len(glob.glob(f"{data}/{miss['id']}/body/f*.png"))
    check("body camera: one frame in two recorded", nb == (miss["results"]["body"]["frames"] + 1) // 2, f"{nb} of {miss['results']['body']['frames']}")
    kinds = http("/api/report")["kinds"]
    check("report by defect type", miss["kind"] == "crack" and kinds["crack"]["n"] == 2 and kinds["crack"]["FN"] == 1
          and kinds["crack"]["nok_by"] == {"lip": 1} and "by defect type" in http("/api/report")["text"], str(kinds))

    print("4. labels in Roboflow format")
    r = http("/api/label", {"id": miss["id"], "st": "lip", "i": 2, "boxes": [{"x0": 80, "y0": 80, "x1": 120, "y1": 125, "cls": "crack"}]})
    name = r["label"]["name"]
    xml = open(f"{data}/dataset/lip_det/labeled/{name}.xml").read()
    img = cv2.imread(f"{data}/dataset/lip_det/labeled/{name}.jpg")
    check("image + Pascal VOC with the box", "<name>crack</name>" in xml and "<xmin>80</xmin>" in xml and f"<filename>{name}.jpg</filename>" in xml
          and img is not None and f"<width>{img.shape[1]}</width>" in xml, name)
    pats = sorted(os.path.basename(p) for p in glob.glob(f"{data}/dataset/lip_cla/NOK/{name}_*.png"))
    check("NOK patches 224x224: operator box and overlapping model box", pats == [f"{name}_h0.png", f"{name}_m0.png"]
          and cv2.imread(f"{data}/dataset/lip_cla/NOK/{pats[0]}").shape[:2] == (224, 224), str(pats))
    r = http("/api/label", {"id": fp["id"], "st": "lip", "i": 0, "boxes": []})
    n2 = r["label"]["name"]
    check("false positive -> null image + OK patch", os.path.exists(f"{data}/dataset/lip_det/null/{n2}.xml")
          and "<object>" not in open(f"{data}/dataset/lip_det/null/{n2}.xml").read()
          and len(glob.glob(f"{data}/dataset/lip_cla/OK/{n2}_m0.png")) == 1)
    http("/api/label", {"id": miss["id"], "st": "lip", "i": 2, "boxes": []})
    check("label changed: old files removed", not os.path.exists(f"{data}/dataset/lip_det/labeled/{name}.jpg")
          and not glob.glob(f"{data}/dataset/lip_cla/NOK/{name}_*") and os.path.exists(f"{data}/dataset/lip_det/null/{name}.jpg"))
    bad = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/label", data=json.dumps(
        {"id": miss["id"], "st": "lip", "i": 1, "boxes": [{"x0": 1, "y0": 1, "x1": 50, "y1": 50, "cls": "nonexistent"}]}).encode())
    try:
        urllib.request.urlopen(bad, timeout=5)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    check("unknown class refused", code == 400)

    print("5. report and restart")
    rep = http("/api/report")
    check("report: 1 miss of 2, bottle number kept", rep["summary"]["FN"] == 1 and rep["summary"]["n_defect"] == 2
          and any(e["bottle"] == "17" for e in rep["errors"]), rep["text"].splitlines()[-1])
    check("0 of 600 -> below 0.5%, 1 of 600 -> 0.79%, 0 of 299 -> below 1%",
          abs(report.upper_bound(0, 600) - 0.00498) < 2e-5 and abs(report.upper_bound(1, 600) - 0.00788) < 5e-5
          and report.upper_bound(0, 299) < 0.01 < report.upper_bound(0, 298), f"{report.upper_bound(1, 600):.5f}")
    con2 = Console(cfg)
    check("session survives a console restart", con2.session is not None and len(con2.session["entries"]) == 4
          and con2.session["entries"][fp["id"]]["bottle"] == "17")

    print("5b. deleting")
    http("/api/capture/delete", {"all": True})
    check("captured photos deleted", http("/api/capture")["count"] == 0 and not glob.glob(f"{data}/capture/*/*.png"))
    http("/api/cycle/delete", {"id": miss["id"]})
    check("cycle deleted with its photos and labels", not os.path.isdir(f"{data}/{miss['id']}")
          and not os.path.exists(f"{data}/dataset/lip_det/null/{name}.jpg") and http("/api/state")["session"]["count"] == 3
          and http("/api/report")["summary"]["FN"] == 0)

    print("6. the PLC wins over the console")
    res = {}
    t = threading.Thread(target=lambda: res.update(http("/api/manual", {"st": "lip", "window_s": 3.0})))
    t.start()
    time.sleep(0.5)
    row = plc_cycle(5)
    t.join()
    check("manual window interrupted, PLC cycle answered on time", res.get("ok") is False and row["cycle"] == 5
          and row["results"]["lip"]["status"] == "OK" and row["results"]["lip"]["elapsed_ms"] < 480, f"{res.get('note')} / {row['results']['lip']}")

    print("7. manual validation: one frame at a time")
    http("/api/session/default", {"truth": "defect"})
    http("/api/session/bottle", {"bottle": "7"})
    n0 = http("/api/state")["session"]["count"]
    t0 = time.monotonic()
    s1 = http("/api/shot", {})                                       # detector finds nothing: a miss on this side
    dt = time.monotonic() - t0
    time.sleep(0.5)
    d = http(f"/api/cycle?id={s1['id']}")
    row = http("/api/state")["session"]["rows"][0]
    check("one frame inspected, answered at once", s1["ok"] and s1["verdict"] == "OK" and dt < 1.0
          and len(d["stations"]["lip"]["frames"]) == 1 and list(d["stations"]) == ["lip"], f"{dt:.2f}s {s1}")
    check("the frame is a row of the session with the bottle number", row["id"] == s1["id"] and row["mode"] == "shot"
          and row["bottle"] == "7" and row["outcome"] == "FN" and row["results"]["lip"]["frames"] == 1
          and http("/api/state")["session"]["count"] == n0 + 1, str(row))
    FAKES["lip_det"].preds, FAKES["lip_cla"].answer = [CRACK], ("NOK", 0.93)
    s2 = http("/api/shot", {})                                       # same bottle turned by hand: caught
    time.sleep(0.5)
    http("/api/session/bottle", {"bottle": "8"})
    s3 = http("/api/shot", {})                                       # next bottle, no defect visible on this side
    time.sleep(0.5)
    http("/api/label", {"id": s3["id"], "st": "lip", "i": 0, "boxes": []})
    rows = {r["id"]: r for r in http("/api/state")["session"]["rows"]}
    check("label on a single frame sets its truth", rows[s2["id"]]["outcome"] == "TP" and rows[s3["id"]]["truth"] == "good"
          and rows[s3["id"]]["outcome"] == "FP", str(rows[s3["id"]]))
    http("/api/label", {"id": s3["id"], "st": "lip", "i": 0, "boxes": [{"x0": 80, "y0": 60, "x1": 140, "y1": 120, "cls": "crack"}]})
    rep = http("/api/report")
    check("report per bottle: 2 defective bottles, none missed", rep["bottles"]["n_defect"] == 2 and rep["bottles"]["FN"] == 0
          and "per bottle" in rep["text"], str(rep["bottles"]))
    keys = [k for _, k in con._push_files("validation", "t1")]
    check("session upload list: log, report, single frames", "nice/validation/t1/session.jsonl" in keys
          and "nice/validation/t1/report.txt" in keys and sum(k.endswith("/lip/f000.png") for k in keys) >= 3
          and http("/api/push", {"kind": "validation", "ref": "t1"})["ok"] is False, str(keys[:6]))
    keys = [k for _, k in con._push_files("manual", s1["id"])]
    check("manual upload list keeps raw and annotated", any(k.endswith("/lip/annotated/f000.jpg") for k in keys)
          and all(k.startswith("nice/manual/") for k in keys), str(keys))
    Console(cfg)                                                      # a restart keeps the bottle number
    check("bottle number survives a restart", Console(cfg).session["bottle"] == "8")

    time.sleep(float(os.environ.get("BIG400_TEST_HOLD", 0)))       # keep the page up to look at it
    http("/api/session/delete", {"name": "t1"})
    check("session deleted with all its cycles", http("/api/state")["session"] is None and not os.path.exists(f"{data}/sessions/t1.jsonl")
          and not glob.glob(f"{data}/cycles/*/*_c*") and not glob.glob(f"{data}/dataset/lip_det/*/*.jpg"))
    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
