"""Offline replay of the lip cascade on the recorded frames of a validation session.

The detector runs with a low confidence floor on every recorded lip frame and the patch classifier
on the best candidates, so that one can see what the models would answer with other thresholds
(or what new models answer on bottles they have never been trained on).

    python tools/replay_lip.py SESSION [--kind crack] [--missed] [--floor 0.05] [--top-k 3] [--out FILE]
                               [--det-engine FILE] [--cla-engine FILE]      new models, before putting them in production

One heavy job at a time on the Jetson: stop the Roboflow container first, cap with systemd-run.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from big400 import config                                    # noqa: E402
from big400.models import build                              # noqa: E402
from big400.report import load_session                       # noqa: E402
from big400.stations import crop_patch_with_margin           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--data", default=os.path.expanduser("~/big400_data"))
    ap.add_argument("--kind", default="", help="only cycles whose defect type contains this text ('good' = good bottles)")
    ap.add_argument("--missed", action="store_true", help="only cycles where the lip station did not answer NOK")
    ap.add_argument("--floor", type=float, default=0.05, help="detector confidence floor")
    ap.add_argument("--top-k", type=int, default=0, help="candidates per frame sent to the classifier (0 = as configured)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--det-engine", default="", help="detector engine to try instead of the configured one")
    ap.add_argument("--cla-engine", default="", help="classifier engine to try instead of the configured one")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    cfg = config.load()
    s = cfg["stations"]["lip"]
    cfg["models"][s["detector"]]["confidence"] = a.floor
    if a.det_engine:
        cfg["models"][s["detector"]]["engine"] = a.det_engine
    if a.cla_engine:
        cfg["models"][s["classifier"]]["engine"] = a.cla_engine
    det = build(s["detector"], cfg)
    cla = build(s["classifier"], cfg)
    det.warmup()
    cla.warmup()
    top_k = a.top_k or int(s.get("top_k", 3))
    margin, size = float(s.get("patch_margin", 0.35)), int(s.get("patch_size", 224))

    _, cycles = load_session(os.path.join(a.data, "sessions", a.session + ".jsonl"))
    todo = []
    for c in cycles:
        if c.get("void") or c.get("deleted"):
            continue
        kind = c.get("kind") if c.get("truth") == "defect" else "good"
        if a.kind and a.kind not in (kind or ""):
            continue
        if a.missed and ((c.get("results") or {}).get("lip") or {}).get("status") == "NOK":
            continue
        todo.append((c, kind))
    if a.limit:
        todo = todo[:a.limit]

    out, t0 = [], time.monotonic()
    for c, kind in todo:
        frames = []
        for f in sorted(glob.glob(os.path.join(a.data, c["id"], "lip", "f*.png"))):
            img = cv2.imread(f)
            if img is None:
                continue
            fr = {"i": int(os.path.basename(f)[1:-4]), "cands": []}
            for d in det.detect(img, timeout_s=10.0)[:top_k]:
                patch, bbox = crop_patch_with_margin(img, d, margin)
                if patch.size == 0:
                    continue
                label, conf = cla.classify(cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA), timeout_s=10.0)
                fr["cands"].append({"class": d["class"], "det": round(d["confidence"], 3), "bbox": list(bbox),
                                    "nok": round(conf if label == "NOK" else 1.0 - conf, 3)})
            frames.append(fr)
        cand = [(k["det"], k["nok"], fr["i"]) for fr in frames for k in fr["cands"]]
        best_det = max(cand, default=(0, 0, -1))
        best_nok = max(cand, key=lambda x: x[1], default=(0, 0, -1))
        out.append({"id": c["id"], "bottle": c.get("bottle") or "", "kind": kind, "frames": frames})
        print("%-4s %-9s frames %2d  with cand %2d | best det %.2f (nok %.2f) f%03d | best nok %.2f (det %.2f) f%03d | frames nok>=.5: %d" % (
            c.get("bottle") or "", kind, len(frames), sum(1 for fr in frames if fr["cands"]),
            best_det[0], best_det[1], best_det[2], best_nok[1], best_nok[0], best_nok[2],
            sum(1 for fr in frames if any(k["nok"] >= 0.5 for k in fr["cands"]))), flush=True)
    print("%d cycles in %.0f s" % (len(out), time.monotonic() - t0))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"session": a.session, "floor": a.floor, "top_k": top_k, "det_engine": a.det_engine, "cla_engine": a.cla_engine,
                   "cycles": out}, f)


if __name__ == "__main__":
    main()
