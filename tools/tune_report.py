"""Which lip rule fits a tuning session: detector floor, classifier threshold, frames needed for a NOK.

Read from the frames recorded during a validation session (no GPU): every candidate of the lip cascade is
stored with the detector score and the classifier answer, so any stricter rule can be evaluated afterwards.

    python tools/tune_report.py SESSION [--skip N] [--detail]

--skip N leaves out the first N cycles of the session (e.g. bottles passed before a configuration change).
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from big400 import config                                    # noqa: E402
from big400.report import load_session                       # noqa: E402


def load(data, name, skip=0):
    _, cycles = load_session(os.path.join(data, "sessions", name + ".jsonl"))
    rows = []
    for c in cycles[skip:]:
        if c.get("void") or c.get("deleted"):
            continue
        t = c.get("truth")
        k = c.get("kind") if t == "defect" else ("good" if t == "good" else "crack")
        g = "hard" if k == "hard_crack" else ("crack" if (k or "").startswith("crack") else k)
        p = os.path.join(data, c["id"], "lip", "cycle.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        frames = [[(ca["det"]["confidence"], ca["conf"] if ca["label"] == "NOK" else 1.0 - ca["conf"])
                   for ca in fr.get("cands", [])] for fr in d["frames"]]
        rows.append({"g": g, "b": c.get("bottle") or "", "frames": frames, "n": d.get("frames_inspected"),
                     "cap": d.get("capture") or {}, "st": ((c.get("results") or {}).get("lip") or {}).get("status")})
    return rows


def hits(r, floor, th):
    return [any(d >= floor and nk >= th for d, nk in f) for f in r["frames"]]


def count(r, floor, th):
    return sum(hits(r, floor, th))


def run(r, floor, th):
    """Longest run of frames with a NOK candidate, one missing frame tolerated."""
    best = cur = gap = 0
    for h in hits(r, floor, th):
        if h:
            cur, gap = cur + 1, 0
        elif cur and gap == 0:
            gap = 1
        else:
            cur = gap = 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    rows = load(config.resolve(config.load()["data_dir"]), a.session, a.skip)
    n = collections.Counter(r["g"] for r in rows)
    print(a.session, dict(n))
    for g in n:
        v = sorted(r["n"] for r in rows if r["g"] == g)
        ni = sorted(r["cap"].get("not_inspected", 0) for r in rows if r["g"] == g)
        print("  %-5s frames inspected min %d median %d max %d | bottles with frames of the turn not inspected: %d (max %d)" % (
            g, v[0], v[len(v) // 2], v[-1], sum(1 for x in ni if x), ni[-1]))
    res = []
    for mode, fn in (("frames", count), ("in a row", run)):
        for floor in (0.2, 0.3, 0.4, 0.5):
            for th in (0.5, 0.6, 0.7, 0.8, 0.9):
                for mf in (1, 2, 3, 4, 5):
                    h = collections.Counter(r["g"] for r in rows if fn(r, floor, th) >= mf)
                    res.append((h["good"], -h["crack"], -h["hard"], floor, th, mf, mode))
    print("  floor  nok_th  needed          | crack | hard | good rejected")
    for gr, ck, hd, floor, th, mf, mode in sorted(res)[:18]:
        print("  %.1f    %.1f     %d %-9s | %d/%d | %d/%d | %d/%d" % (floor, th, mf, mode, -ck, n["crack"], -hd, n["hard"], gr, n["good"]))
    if a.detail:
        for r in rows:
            print(" %-5s %-4s lip=%-3s n=%2d | NOK frames (run) nok>=.5: %2d(%2d)  .6: %2d(%2d)  .7: %2d(%2d)  .8: %2d(%2d)  .9: %2d(%2d) | floor .4/.6: %2d" % (
                r["g"], r["b"], r["st"], r["n"], *[x for th in (.5, .6, .7, .8, .9) for x in (count(r, .2, th), run(r, .2, th))], count(r, .4, .6)))


if __name__ == "__main__":
    main()
