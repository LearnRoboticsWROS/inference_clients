#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a TensorRT FP16 engine from a Roboflow model, for backend: tensorrt.

    .venv-edge/bin/python tools/build_engine.py --name lip_det_da2vm_35 \
        --model-id big400-lip-insp-before-cleaning-da2vm/35 --download

Steps
  1. find the ONNX weights in the Roboflow server cache (~/.inference/cache/cache/<model_id>);
     --download asks the local Roboflow server to fetch them first
  2. copy them to models/onnx/ (independent from the server cache)
  3. rewrite the operators TensorRT does not support (SplitToSequence / SequenceAt in ViT exports)
  4. run trtexec at low priority and write models/engines/<name>.fp16.engine + <name>.fp16.json
     (the .json holds classes and preprocessing; the runtime reads it)

Then point config/big400.yaml -> models.<x>.engine to the new file, run
tools/parity_test.py and restart the vision service.

The build needs about 3 GB of free RAM and several minutes per model. Do not run it
while production is inspecting: it uses the GPU.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.expanduser("~/.inference/cache/cache")
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def download(model_id, api_url, api_key):
    import requests
    print(f"asking {api_url} to load {model_id} (downloads the weights)...")
    r = requests.post(f"{api_url}/model/add", json={"model_id": model_id, "api_key": api_key}, timeout=300)
    r.raise_for_status()


def read_metadata(model_dir, model_id):
    with open(os.path.join(model_dir, "model_type.json")) as f:
        mt = json.load(f)
    with open(os.path.join(model_dir, "environment.json")) as f:
        env = json.load(f)
    task, mtype = mt.get("project_task_type"), str(mt.get("model_type", ""))
    if task == "object-detection" and mtype.startswith("rfdetr"):
        arch = "rfdetr"
    elif task == "object-detection" and mtype.startswith("yolo26"):
        arch = "yolo_e2e"
    elif task == "classification":
        arch = "classifier"
    else:
        sys.exit(f"unsupported model type {task}/{mtype}: use backend roboflow_http for this model")
    pre = env.get("PREPROCESSING", {})
    pre = json.loads(pre) if isinstance(pre, str) else pre
    fmt = pre.get("resize", {}).get("format", "Stretch to")
    extra = [k for k in pre if k not in ("resize", "auto-orient")]
    if extra:
        sys.exit(f"model uses preprocessing steps not implemented in the TensorRT backend: {extra}")
    cn = os.path.join(model_dir, "class_names.txt")
    if os.path.exists(cn):
        with open(cn) as f:
            classes = [x.strip() for x in f.read().splitlines() if x.strip()]
    elif env.get("CLASS_LIST"):
        classes = list(env["CLASS_LIST"])
    else:
        cm = env.get("CLASS_MAP", {})
        classes = [cm[k] for k in sorted(cm, key=int)]
    return {"arch": arch, "model_type": mtype, "model_id": model_id,
            "resize": "stretch" if fmt == "Stretch to" else "letterbox", "resize_format": fmt,
            "classes": classes, "norm": "server"}


def fix_sequence_ops(src, dst):
    """SplitToSequence + SequenceAt (torch.unbind) -> Gather. Returns the number of nodes rewritten."""
    import onnx
    from onnx import helper
    model = onnx.load(src)
    g = model.graph
    seqs = {}
    for n in g.node:
        if n.op_type == "SplitToSequence":
            attrs = {a.name: a.i for a in n.attribute}
            has_split = len(n.input) > 1 and n.input[1] != ""
            seqs[n.output[0]] = (n.input[0], attrs.get("axis", 0), attrs.get("keepdims", 1), has_split)
    if not seqs:
        return 0
    nodes, fixed = [], 0
    for n in g.node:
        if n.op_type == "SplitToSequence" and n.output[0] in seqs:
            continue
        if n.op_type == "SequenceAt" and n.input[0] in seqs:
            data, axis, keepdims, has_split = seqs[n.input[0]]
            if has_split or keepdims != 0:
                sys.exit("SplitToSequence with explicit split or keepdims=1: not handled, use backend roboflow_http")
            nodes.append(helper.make_node("Gather", [data, n.input[1]], list(n.output), axis=axis, name=n.name + "_gather"))
            fixed += 1
            continue
        if any(i in seqs for i in n.input):
            sys.exit(f"sequence used by unsupported node {n.op_type}: use backend roboflow_http")
        nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(model, dst)
    return fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="engine name, e.g. lip_det_da2vm_35")
    ap.add_argument("--model-id", required=True, help="Roboflow model id, e.g. big400-lip-insp-before-cleaning-da2vm/35")
    ap.add_argument("--onnx", default=None, help="ONNX file (default: Roboflow cache or models/onnx/<name>.onnx)")
    ap.add_argument("--download", action="store_true", help="fetch the weights through the local Roboflow server")
    ap.add_argument("--api-url", default="http://localhost:9001")
    ap.add_argument("--fp32", action="store_true", help="build FP32 instead of FP16 (slower, for debugging accuracy)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the engine exists")
    args = ap.parse_args()

    onnx_dir, eng_dir, log_dir = (os.path.join(ROOT, "models", d) for d in ("onnx", "engines", "logs"))
    for d in (onnx_dir, eng_dir, log_dir):
        os.makedirs(d, exist_ok=True)
    prec = "fp32" if args.fp32 else "fp16"
    engine = os.path.join(eng_dir, f"{args.name}.{prec}.engine")
    if os.path.exists(engine) and not args.force:
        sys.exit(f"{engine} exists (use --force to rebuild)")

    model_dir = os.path.join(CACHE, args.model_id)
    local = os.path.join(onnx_dir, f"{args.name}.onnx")
    if args.download:
        key = os.environ.get("ROBOFLOW_API_KEY", "")
        if not key:
            sys.exit("ROBOFLOW_API_KEY not set:  set -a; source config/secrets.env; set +a")
        download(args.model_id, args.api_url, key)
    src = args.onnx or next((p for p in (os.path.join(model_dir, "weights.onnx"), os.path.join(model_dir, "best.onnx"))
                             if os.path.exists(p)), None)
    if src:
        if os.path.abspath(src) != os.path.abspath(local):
            shutil.copyfile(src, local)
        for f in ("model_type.json", "environment.json", "class_names.txt"):
            if os.path.exists(os.path.join(model_dir, f)):
                shutil.copyfile(os.path.join(model_dir, f), os.path.join(onnx_dir, f"{args.name}.{f}"))
    if not os.path.exists(local):
        sys.exit(f"no ONNX for {args.model_id}: not in {model_dir}. Use --download (Roboflow server running) or --onnx.")

    # metadata: from the server cache, or from the copies saved next to the ONNX
    meta_dir = model_dir if os.path.exists(os.path.join(model_dir, "model_type.json")) else None
    if meta_dir is None:
        tmp = os.path.join(onnx_dir, f".{args.name}.meta")
        os.makedirs(tmp, exist_ok=True)
        for f in ("model_type.json", "environment.json", "class_names.txt"):
            p = os.path.join(onnx_dir, f"{args.name}.{f}")
            if os.path.exists(p):
                shutil.copyfile(p, os.path.join(tmp, f))
        meta_dir = tmp
    meta = read_metadata(meta_dir, args.model_id)

    build_onnx = local
    fixed_path = os.path.join(onnx_dir, f"{args.name}.trt.onnx")
    n = fix_sequence_ops(local, fixed_path)
    if n:
        print(f"rewrote {n} SequenceAt nodes as Gather -> {os.path.basename(fixed_path)}")
        build_onnx = fixed_path

    free = mem_available_mb()
    if free < 2500:
        sys.exit(f"only {free} MB of RAM available: the build needs ~3 GB. Stop the Roboflow container "
                 f"(docker stop inference-server) and the vision service, then retry.")

    cmd = ["nice", "-n", "10", "taskset", "-c", "0-3", TRTEXEC, f"--onnx={build_onnx}", f"--saveEngine={engine}.tmp",
           "--memPoolSize=workspace:2048M", "--duration=3"] + ([] if args.fp32 else ["--fp16"])
    log_path = os.path.join(log_dir, f"{args.name}.{prec}.build.log")
    print(f"building {os.path.basename(engine)} ({meta['arch']}, {meta['model_type']}) - several minutes, log: {log_path}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(engine + ".tmp"):
        if os.path.exists(engine + ".tmp"):
            os.remove(engine + ".tmp")
        sys.exit(f"trtexec failed (rc={rc}), see {log_path}")
    os.replace(engine + ".tmp", engine)
    with open(local, "rb") as f:
        meta["onnx_sha256"] = hashlib.sha256(f.read()).hexdigest()
    meta.update({"precision": prec, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "build_s": round(time.time() - t0)})
    with open(os.path.splitext(engine)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    lat = ""
    with open(log_path) as f:
        for line in f:
            if "GPU Compute Time" in line and "mean" in line:
                lat = line.split("mean = ")[1].split(",")[0]
    print(f"done in {time.time() - t0:.0f}s: {engine}" + (f"  (GPU time {lat})" if lat else ""))


if __name__ == "__main__":
    main()
