# -*- coding: utf-8 -*-
"""
Numbers of a validation session: confusion matrix and what can be claimed from it.

A session is a list of cycles, each with the answer of the system (OK / NOK / ERR) and the
truth given by the operator (defect / good). From the counts:

    miss rate         = defective bottles answered OK / defective bottles
    false reject rate = good bottles answered NOK / good bottles

For each rate the report gives the value observed and the exact (Clopper-Pearson) one-sided
upper bound: "with 95% confidence the true rate is below X". With 0 misses out of n the bound
is about 3/n, so 0 out of 600 gives "below 0.5%".

    python -m big400.report <session.jsonl>
"""
import json
import math
import sys


def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def upper_bound(k, n, conf=0.95):
    """Exact one-sided upper confidence bound for a proportion: k events out of n."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if _binom_cdf(k, n, mid) > 1.0 - conf:
            lo = mid
        else:
            hi = mid
    return hi


def verdict(results, judged):
    """Answer of the system for one bottle from the stations that count."""
    st = [results.get(s, {}).get("status") for s in judged]
    if any(s == "NOK" for s in st):
        return "NOK"
    return "OK" if st and all(s == "OK" for s in st) else "ERR"


def outcome(v, truth):
    if truth not in ("defect", "good"):
        return ""
    if v == "ERR":
        return "ERR"
    if truth == "defect":
        return "TP" if v == "NOK" else "FN"
    return "TN" if v == "OK" else "FP"


KIND_STATIONS = {}    # {"crack_75": ["lip"]}: a defect of this type counts as caught only if one of these stations says NOK


def configure(cfg):
    """Read console.kind_stations from the configuration (console, tools)."""
    KIND_STATIONS.clear()
    for k, sts in ((cfg.get("console") or {}).get("kind_stations") or {}).items():
        KIND_STATIONS[str(k)] = [sts] if isinstance(sts, str) else [str(x) for x in sts]


def counted_verdict(e):
    """The verdict that counts for the statistics. A crack on the lip rejected by the body station for dirt
    is a bottle rejected by luck, not a crack that was found."""
    sts = KIND_STATIONS.get(e.get("kind") or "") if e.get("truth") == "defect" else None
    if sts and isinstance(e.get("results"), dict):
        return verdict(e["results"], sts)
    return e.get("verdict")


def outcome_of(e):
    return outcome(counted_verdict(e), e.get("truth"))


def load_session(path):
    """Replays the event file of a session. Returns (meta, [cycle entries in order])."""
    meta, cycles = {}, {}
    with open(path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            ev = e.get("ev")
            if ev == "start":
                meta = e
            elif ev == "stop":
                meta["stopped"] = e.get("t")
            elif ev == "default":
                meta["default_truth"] = e.get("default_truth", "")
                if "default_kind" in e:
                    meta["default_kind"] = e["default_kind"]
            elif ev == "bottle":
                meta["bottle"] = e.get("bottle", "")
            elif ev == "cycle":
                cycles[e["id"]] = e
            elif ev == "delete":
                cycles.pop(e.get("id"), None)
            elif ev == "set" and e.get("id") in cycles:
                cycles[e["id"]].update({k: v for k, v in e.items() if k not in ("ev", "id", "t")})
            elif ev == "label" and e.get("id") in cycles:
                cycles[e["id"]].setdefault("labels", {})[f"{e['station']}:{e['frame']}"] = e.get("n_boxes", 0)
            elif ev == "unlabel" and e.get("id") in cycles:
                cycles[e["id"]].get("labels", {}).pop(f"{e['station']}:{e['frame']}", None)
    return meta, list(cycles.values())


def by_bottle(cycles):
    """Manual validation: the single frames taken of one bottle (same bottle number) count as one bottle seen
    from several sides, like the frames of a turn. Defective if the defect was visible in at least one frame;
    caught if the system answered NOK on a frame where the defect was visible."""
    groups = {}
    for e in cycles:
        if e.get("mode") == "shot" and not e.get("void") and e.get("bottle") and e.get("truth") in ("defect", "good"):
            groups.setdefault(str(e["bottle"]), []).append(e)
    out = []
    for b, es in groups.items():
        truth = "defect" if any(e["truth"] == "defect" for e in es) else "good"
        vs = [e.get("verdict") for e in es if truth == "good" or e["truth"] == "defect"]
        v = "NOK" if "NOK" in vs else ("OK" if all(x == "OK" for x in vs) else "ERR")
        out.append({"id": f"{len(es)} frames", "bottle": b, "truth": truth, "verdict": v})
    return out


def by_kind(cycles, conf=0.95):
    """Defective bottles by the defect type given by the operator: how many were rejected, and by which station."""
    out = {}
    for e in cycles:
        if e.get("void") or e.get("truth") != "defect":
            continue
        k = out.setdefault(e.get("kind") or "unspecified", {"n": 0, "TP": 0, "FN": 0, "ERR": 0, "nok_by": {}})
        k[outcome_of(e)] += 1
        k["n"] += 1
        for st, r in (e.get("results") or {}).items():
            if r.get("status") == "NOK":
                k["nok_by"][st] = k["nok_by"].get(st, 0) + 1
    for k in out.values():
        n = k["TP"] + k["FN"]
        k["miss_rate"] = k["FN"] / n if n else None
        k["miss_rate_upper"] = upper_bound(k["FN"], n, conf)
    return out


def summarize(cycles, conf=0.95):
    c = {"TP": 0, "FN": 0, "TN": 0, "FP": 0, "ERR_defect": 0, "ERR_good": 0, "void": 0, "no_truth": 0}
    for e in cycles:
        if e.get("void"):
            c["void"] += 1
            continue
        o = outcome_of(e)
        if o == "":
            c["no_truth"] += 1
        elif o == "ERR":
            c["ERR_defect" if e["truth"] == "defect" else "ERR_good"] += 1
        else:
            c[o] += 1
    n_def, n_good = c["TP"] + c["FN"], c["TN"] + c["FP"]
    out = dict(c, n_defect=n_def, n_good=n_good, conf=conf)
    out["miss_rate"] = c["FN"] / n_def if n_def else None
    out["miss_rate_upper"] = upper_bound(c["FN"], n_def, conf)
    out["false_reject_rate"] = c["FP"] / n_good if n_good else None
    out["false_reject_upper"] = upper_bound(c["FP"], n_good, conf)
    return out


def text(meta, cycles):
    s = summarize(cycles)
    pct = lambda v: "n/a" if v is None else f"{100 * v:.2f}%"        # noqa: E731
    lines = [f"Session {meta.get('name', '?')}   stations judged: {', '.join(meta.get('judged', []))}",
             f"cycles: {len(cycles)}  (void {s['void']}, without truth {s['no_truth']})", "",
             f"                    system NOK   system OK   error (not OK)",
             f"defective {s['n_defect'] + s['ERR_defect']:5d}    {s['TP']:8d}   {s['FN']:9d}   {s['ERR_defect']:8d}",
             f"good      {s['n_good'] + s['ERR_good']:5d}    {s['FP']:8d}   {s['TN']:9d}   {s['ERR_good']:8d}", "",
             f"missed defects (false negatives): {s['FN']} of {s['n_defect']} = {pct(s['miss_rate'])}"
             f"   -> with {int(s['conf'] * 100)}% confidence below {pct(s['miss_rate_upper'])}",
             f"good bottles rejected (false positives): {s['FP']} of {s['n_good']} = {pct(s['false_reject_rate'])}"
             f"   -> with {int(s['conf'] * 100)}% confidence below {pct(s['false_reject_upper'])}"]
    bad = [e for e in cycles if not e.get("void") and outcome_of(e) in ("FN", "FP", "ERR")]
    kinds = by_kind(cycles)
    if kinds and set(kinds) != {"unspecified"}:
        lines += ["", "defective bottles by defect type  [stations that answered NOK]:"]
        for name, k in sorted(kinds.items()):
            by = ", ".join(f"{st} {n}" for st, n in sorted(k["nok_by"].items())) or "-"
            lines.append(f"  {name:14s} {k['n']:4d}: missed {k['FN']}" + (f", errors {k['ERR']}" if k["ERR"] else "")
                         + f" = {pct(k['miss_rate'])}  -> below {pct(k['miss_rate_upper'])}   [{by}]")
    shots = sum(1 for e in cycles if e.get("mode") == "shot")
    if shots:
        lines[1] += f"   of which single frames taken by hand: {shots}"
        bb = by_bottle(cycles)
        if bb:
            sb = summarize(bb)
            lines += ["", f"per bottle (frames with the same bottle number together): {len(bb)} bottles",
                      f"  defective {sb['n_defect']}: missed {sb['FN']} = {pct(sb['miss_rate'])}"
                      f"   -> with {int(sb['conf'] * 100)}% confidence below {pct(sb['miss_rate_upper'])}",
                      f"  good {sb['n_good']}: rejected {sb['FP']} = {pct(sb['false_reject_rate'])}"
                      f"   -> with {int(sb['conf'] * 100)}% confidence below {pct(sb['false_reject_upper'])}"]
            lines += [f"  {outcome_of(e):3s}  bottle {e['bottle']:>5}  ({e['id']})" for e in bb
                      if outcome_of(e) in ("FN", "FP", "ERR")]
    if bad:
        lines += ["", "cycles to look at:"]
        lines += [f"  {outcome_of(e):3s}  bottle {e.get('bottle') or '-':>5}  {e['id']}  {e.get('kind') or ''}  "
                  + " ".join(f"{st}={r.get('status')}" for st, r in (e.get("results") or {}).items()) for e in bad]
    return "\n".join(lines)


if __name__ == "__main__":
    print(text(*load_session(sys.argv[1])))
