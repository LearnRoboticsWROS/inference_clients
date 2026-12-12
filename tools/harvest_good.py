"""Examples of good bottles for the lip models, taken from the recorded frames of validation sessions.

On a bottle the operator declared good, whatever the lip detector proposes is by definition not a defect.
The detector runs with a low confidence floor on the recorded lip frames of the good bottles, then:
  - the patches of its candidates go to lip_cla/OK (first the ones the current classifier finds hardest,
    then a spread over the turn);
  - the frames where the detector was most tempted are saved as null images (lip_det/null), together with
    the frames where the station really proposed a candidate in production.

    python tools/harvest_good.py SESSION [SESSION ...] [--floor 0.05] [--step 2] [--patches 6] [--nulls 2]

Only TRAIN sessions: CONTROL and TEST bottles are never used for training.
One heavy job at a time on the Jetson: stop the Roboflow container first, cap with systemd-run.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from big400 import config                                    # noqa: E402
from big400.dataset import Dataset, frame_name, _iou          # noqa: E402
from big400.models import build                              # noqa: E402
from big400.report import load_session                       # noqa: E402
from big400.stations import crop_patch_with_margin           # noqa: E402


def box_of(d):
    return (d["x"] - d["width"] / 2, d["y"] - d["height"] / 2, d["x"] + d["width"] / 2, d["y"] + d["height"] / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--floor", type=float, default=0.05, help="detector confidence floor")
    ap.add_argument("--top-k", type=int, default=0, help="candidates per frame (0 = as configured)")
    ap.add_argument("--step", type=int, default=2, help="one recorded frame in N")
    ap.add_argument("--patches", type=int, default=6, help="OK patches per bottle")
    ap.add_argument("--nulls", type=int, default=2, help="null images per bottle, besides the production candidates")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--det-engine", default="", help="detector engine to use instead of the configured one (a new model)")
    ap.add_argument("--cla-engine", default="", help="classifier engine to use instead of the configured one")
    ap.add_argument("--tag", default="g", help="letter in the patch file names (one per detector the patches come from)")
    ap.add_argument("--min-det", type=float, default=0.0, help="keep only candidates the detector scores at least this")
    ap.add_argument("--patches-only", action="store_true", help="no null images: only patches for the classifier")
    ap.add_argument("--labeled", action="store_true",
                    help="also: on the frames the operator boxed, the detector candidates on a boxed defect become NOK patches")
    ap.add_argument("--dry-run", action="store_true")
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
    ds = Dataset(cfg)

    todo, recs = [], {}
    for name in a.sessions:
        _, cycles = load_session(os.path.join(ds.data, "sessions", name + ".jsonl"))
        recs.update({c["id"]: name for c in cycles if not c.get("void") and not c.get("deleted") and c.get("truth") == "defect"})
        todo += [(name, c) for c in cycles if not c.get("void") and not c.get("deleted") and c.get("truth") == "good"]
    if a.limit:
        todo = todo[:a.limit]

    n_patch = n_null = 0
    t0 = time.monotonic()
    for name, c in todo:
        rec = c["id"]
        try:
            meta = ds.cycle(rec, "lip")
        except (OSError, ValueError):
            continue
        done = ds.labels_of(rec, "lip")                       # frames the operator already labelled: never touched
        prod = {int(f["i"]): f["cands"] for f in meta["frames"] if f.get("cands")}
        files = sorted(glob.glob(os.path.join(ds.data, rec, "lip", "f*.png")))
        idx = [int(os.path.basename(f)[1:-4]) for f in files]
        pick = sorted(set(idx[::max(1, a.step)]) | (set(prod) & set(idx)))
        cands = []                                            # (frame, det dict, NOK probability)
        for i in pick:
            if i in done:
                continue
            img = cv2.imread(ds.frame_path(rec, "lip", i))
            if img is None:
                continue
            for d in det.detect(img, timeout_s=10.0)[:top_k]:
                patch, _ = crop_patch_with_margin(img, d, margin)
                if patch.size == 0:
                    continue
                label, conf = cla.classify(cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA), timeout_s=10.0)
                if d["confidence"] >= a.min_det:
                    cands.append((i, d, conf if label == "NOK" else 1.0 - conf))

        rnd = random.Random(rec)
        hard = sorted(cands, key=lambda x: -x[2])
        chosen, frames_used = [], set()
        for x in hard:                                        # hardest for the classifier, one per frame
            if len(chosen) >= (a.patches + 1) // 2:
                break
            if x[0] not in frames_used:
                chosen.append(x)
                frames_used.add(x[0])
        rest = [x for x in cands if x[0] not in frames_used]
        rnd.shuffle(rest)
        for x in rest:                                        # then a spread over the turn
            if len(chosen) >= a.patches:
                break
            if x[0] not in frames_used:
                chosen.append(x)
                frames_used.add(x[0])

        nulls = [i for i in prod if i not in done]
        for x in sorted(cands, key=lambda x: -x[1]["confidence"]):
            if len(nulls) >= len(prod) + a.nulls:
                break
            if x[0] not in nulls:
                nulls.append(x[0])
        if not nulls and pick:
            nulls = [pick[len(pick) // 2]]
        if a.patches_only:
            nulls = []

        if not a.dry_run:
            for i in nulls:
                ds.save(rec, "lip", i, [], info={"auto": "good_bottle", "session": name})
            for k, (i, d, nok) in enumerate(chosen):
                if i in prod and any(_iou(box_of(d), box_of(p["det"])) >= 0.5 for p in prod[i]) and i in nulls:
                    continue                                  # already cut by save() as a production candidate
                work = cv2.imread(ds.frame_path(rec, "lip", i), cv2.IMREAD_GRAYSCALE)
                patch, _ = crop_patch_with_margin(work, d, margin)
                if patch.size == 0:
                    continue
                fn = frame_name(ds.site, "lip", rec, i)
                rel = f"lip_cla/OK/{fn}_{a.tag}{k}.png"
                os.makedirs(os.path.dirname(os.path.join(ds.root, rel)), exist_ok=True)
                cv2.imwrite(os.path.join(ds.root, rel), cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA))
                with open(os.path.join(ds.root, "harvest.jsonl"), "a") as f:
                    f.write(json.dumps({"t": round(time.time(), 1), "file": rel, "rec": rec, "frame": i, "session": name,
                                        "det": round(d["confidence"], 3), "class": d["class"], "nok": round(nok, 3),
                                        "floor": a.floor}) + "\n")
        n_patch += len(chosen)
        n_null += len(nulls)
        print("%-14s %-4s frames %2d cands %3d | max det %.2f max nok %.2f | patches %d nulls %d" % (
            name, c.get("bottle") or "", len(pick), len(cands), max((x[1]["confidence"] for x in cands), default=0),
            max((x[2] for x in cands), default=0), len(chosen), len(nulls)), flush=True)
    n_nok = 0
    if a.labeled:                                             # the defects as this detector frames them
        last = {}
        with open(os.path.join(ds.root, "labels.jsonl")) as f:
            for line in f:
                e = json.loads(line)
                last[e["name"]] = e
        for e in last.values():
            if e.get("removed") or e["station"] != "lip" or not e.get("boxes") or e["rec"] not in recs:
                continue
            img = cv2.imread(ds.frame_path(e["rec"], "lip", e["frame"]))
            if img is None:
                continue
            for k, d in enumerate(det.detect(img, timeout_s=10.0)[:top_k]):
                if not any(_iou(box_of(d), (b["x0"], b["y0"], b["x1"], b["y1"])) >= 0.3 for b in e["boxes"]):
                    continue
                work = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                patch, _ = crop_patch_with_margin(work, d, margin)
                if patch.size == 0:
                    continue
                rel = f"lip_cla/NOK/{e['name']}_{a.tag}{k}.png"
                n_nok += 1
                if not a.dry_run:
                    cv2.imwrite(os.path.join(ds.root, rel), cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA))
                    with open(os.path.join(ds.root, "harvest.jsonl"), "a") as f:
                        f.write(json.dumps({"t": round(time.time(), 1), "file": rel, "rec": e["rec"], "frame": e["frame"],
                                            "session": recs[e["rec"]], "det": round(d["confidence"], 3), "class": d["class"],
                                            "label": "NOK", "floor": a.floor}) + "\n")
        print("%d NOK patches from the detector candidates on boxed defects" % n_nok)
    print("%d good bottles, %d OK patches, %d null images in %.0f s%s" % (
        len(todo), n_patch, n_null, time.monotonic() - t0, " (dry run)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
