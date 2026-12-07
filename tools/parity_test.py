#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check that a TensorRT engine gives the same answers as the Roboflow server.

Two steps, so that the server and the engine never have to be in memory together:

  1) record (Roboflow server running, vision service stopped)
       tools/parity_test.py record --model lip_det --images some_dir/ [--ref models/parity_ref]
     sends every image to the server exactly as v1 did and stores the answers.

  2) check (server can be stopped)
       tools/parity_test.py check [--model lip_det] [--ref models/parity_ref]
     runs the engine configured in config/big400.yaml on the same images and compares.

For each image two inputs are compared with the server answer:
  seen   the image after the JPEG round trip the server applied (tests the implementation)
  sent   the original pixels, as the engine receives them in production (no JPEG any more)
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from big400 import config as cfgmod          # noqa: E402
from big400 import models as M               # noqa: E402

BORDERLINE = 0.03       # confidence difference below which a threshold crossing is numerical noise


def iou(a, b):
    ax0, ay0, ax1, ay1 = a["x"] - a["width"] / 2, a["y"] - a["height"] / 2, a["x"] + a["width"] / 2, a["y"] + a["height"] / 2
    bx0, by0, bx1, by1 = b["x"] - b["width"] / 2, b["y"] - b["height"] / 2, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def match(ref, got):
    """Greedy match by confidence: same class and IoU >= 0.5. Returns [(ref, got)], unmatched ref, unmatched got."""
    got = list(got)
    pairs, miss = [], []
    for r in sorted(ref, key=lambda p: -p["confidence"]):
        best = max((g for g in got if g["class"] == r["class"]), key=lambda g: iou(r, g), default=None)
        if best is not None and iou(r, best) >= 0.5:
            pairs.append((r, best))
            got.remove(best)
        else:
            miss.append(r)
    return pairs, miss, got


def record(args, cfg):
    mcfg = dict(cfg["models"][args.model], backend="roboflow_http")
    conf = 0.0 if mcfg["task"] == "classify" else 0.01
    mcfg["confidence"] = conf
    cfg["models"][args.model] = mcfg
    model = M.build(args.model, cfg)
    os.makedirs(args.ref, exist_ok=True)
    ref_file = os.path.join(args.ref, "ref.json")
    ref = json.load(open(ref_file)) if os.path.exists(ref_file) else []
    ref = [r for r in ref if r["model"] != args.model]
    files = sorted(f for f in glob.glob(os.path.join(args.images, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            continue
        tag = os.path.splitext(os.path.basename(f))[0]
        _, enc = cv2.imencode(".jpg", img)
        cv2.imwrite(os.path.join(args.ref, f"{args.model}__{tag}.sent.png"), img)
        cv2.imwrite(os.path.join(args.ref, f"{args.model}__{tag}.seen.png"), cv2.imdecode(enc, cv2.IMREAD_COLOR))
        extra = {"confidence": conf}
        resp = model._post("/infer/classification" if mcfg["task"] == "classify" else "/infer/object_detection", img, 120.0, extra)
        ref.append({"model": args.model, "tag": tag, "resp": {k: resp[k] for k in ("predictions", "top", "confidence") if k in resp}})
    json.dump(ref, open(ref_file, "w"))
    print(f"recorded {len(files)} images for {args.model} in {args.ref}")


def check(args, cfg):
    ref_file = os.path.join(args.ref, "ref.json")
    ref = json.load(open(ref_file))
    names = [args.model] if args.model else sorted({r["model"] for r in ref if r["model"] in cfg["models"]})
    ok_all = True
    for name in names:
        mcfg = cfg["models"][name]
        if mcfg["backend"] != "tensorrt":
            print(f"{name}: backend is {mcfg['backend']}, nothing to check")
            continue
        model = M.build(name, cfg)
        items = [r for r in ref if r["model"] == name]
        print(f"\n== {name}: {len(items)} images, engine {os.path.basename(mcfg['engine'])}")
        if mcfg["task"] == "classify":
            for variant in ("seen", "sent"):
                d, flips = [], 0
                for r in items:
                    img = cv2.imread(os.path.join(args.ref, f"{name}__{r['tag']}.{variant}.png"), cv2.IMREAD_COLOR)
                    p = model.scores(img)
                    ref_p = {x["class"].upper(): x["confidence"] for x in r["resp"]["predictions"]}
                    got_p = {str(c).upper(): float(v) for c, v in zip(model.classes, p)}
                    d.append(abs(ref_p.get("NOK", 0.0) - got_p.get("NOK", 0.0)))
                    flips += (ref_p.get("NOK", 0) >= 0.5) != (got_p.get("NOK", 0) >= 0.5)
                print(f"  {variant}: |dP(NOK)| mean={np.mean(d):.4f} max={np.max(d):.4f}   decisions changed at 0.50: {flips}/{len(items)}")
                ok_all &= flips == 0 if variant == "seen" else True
            continue
        prod_conf = float(mcfg.get("confidence", 0.4))
        model.confidence = 0.01
        for variant in ("seen", "sent"):
            dconf, ious, n_ref, n_got, miss_hi, extra_hi, flips, borderline = [], [], 0, 0, 0, 0, 0, 0
            for r in items:
                img = cv2.imread(os.path.join(args.ref, f"{name}__{r['tag']}.{variant}.png"), cv2.IMREAD_COLOR)
                got = model.detect(img)
                rp = r["resp"]["predictions"]
                pairs, miss, extra = match(rp, got)
                n_ref += len(rp)
                n_got += len(got)
                dconf += [abs(a["confidence"] - b["confidence"]) for a, b in pairs]
                ious += [iou(a, b) for a, b in pairs]
                # what matters in production: predictions above the engine threshold
                miss_hi += sum(1 for m in miss if m["confidence"] > prod_conf + 0.05)
                extra_hi += sum(1 for e in extra if e["confidence"] > prod_conf + 0.05)
                top_ref = max((p["confidence"] for p in rp), default=0.0)
                top_got = max((p["confidence"] for p in got), default=0.0)
                if (top_ref > prod_conf) != (top_got > prod_conf):
                    # FP16 vs FP32 moves a confidence by ~0.01: a value sitting on the threshold is not a real change
                    if abs(top_ref - top_got) <= BORDERLINE:
                        borderline += 1
                    else:
                        flips += 1
            print(f"  {variant}: server boxes={n_ref} engine boxes={n_got} matched={len(dconf)}  "
                  f"|dconf| mean={np.mean(dconf) if dconf else 0:.4f} max={np.max(dconf) if dconf else 0:.4f}  "
                  f"IoU mean={np.mean(ious) if ious else 1:.3f}  "
                  f"above {prod_conf:.2f}: missing={miss_hi} extra={extra_hi}, images whose outcome changes={flips}/{len(items)}"
                  f" (+{borderline} sitting on the threshold)")
            if variant == "seen":
                ok_all &= (miss_hi == 0 and extra_hi == 0 and flips == 0)
    print("\nPARITY", "OK" if ok_all else "FAILED (see lines above)")
    return 0 if ok_all else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["record", "check"])
    ap.add_argument("--model", default=None, help="model name in config/big400.yaml (check: default all)")
    ap.add_argument("--images", default=None, help="record: folder with images as sent to the model")
    ap.add_argument("--ref", default=os.path.join(ROOT, "models", "parity_ref"))
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = cfgmod.load(args.config)
    if args.cmd == "record":
        if not args.model or not args.images:
            ap.error("record needs --model and --images")
        record(args, cfg)
        return 0
    return check(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
