#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a TensorRT engine from a Roboflow model, for backend: tensorrt.

    .venv-edge/bin/python tools/build_engine.py --name lip_det_da2vm_35 \
        --model-id big400-lip-insp-before-cleaning-da2vm/35 --download      # weights only
    docker stop inference-server
    .venv-edge/bin/python tools/build_engine.py --name lip_det_da2vm_35 \
        --model-id big400-lip-insp-before-cleaning-da2vm/35                 # build

Steps
  1. find the ONNX weights in the Roboflow server cache (~/.inference/cache/cache/<model_id>);
     --download asks the local Roboflow server to fetch them, saves a copy and stops
  2. copy them to models/onnx/ (independent from the server cache)
  3. rewrite the operators TensorRT does not support (SplitToSequence / SequenceAt in ViT exports)
  4. run trtexec at low priority and write models/engines/<name>.<precision>.engine + .json
     (the .json holds classes and preprocessing; the runtime reads it)
     precision: fp16 for detectors, mixed for classifiers (see --precision)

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
    # "remap" (Modify Classes) changes the labels of the dataset, not the image the model receives
    extra = [k for k in pre if k not in ("resize", "auto-orient", "remap")]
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


def _node_inputs(node):
    """Inputs of a node, including the outer tensors used inside If/Loop bodies."""
    names = [i for i in node.input if i]
    for a in node.attribute:
        for sub in ([a.g] if a.HasField("g") else []) + list(a.graphs):
            local = {i.name for i in sub.input} | {i.name for i in sub.initializer}
            for n in sub.node:
                names += [i for i in _node_inputs(n) if i not in local and i not in names]
                local.update(n.output)
    return names


class _Folder:
    """Computes the tensors of a graph that do not depend on the image: constants, shapes,
    position tables (the RoPE sin/cos of a ViT), split sizes."""

    def __init__(self, model):
        import onnx
        self.model = model
        g = model.graph
        inferred = onnx.shape_inference.infer_shapes(model)
        self.shapes = {}
        for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
            t = v.type.tensor_type
            if t.HasField("shape"):
                self.shapes[v.name] = [d.dim_value for d in t.shape.dim]
        self.init = {i.name: i for i in g.initializer}
        self.prod = {o: n for n in g.node for o in n.output}
        self.values = {}
        self.dynamic = {i.name for i in g.input if i.name not in self.init}
        for n in g.node:                      # ONNX graphs are in topological order
            if n.op_type == "Shape":
                if n.input[0] in self.dynamic and not self._static_shape(n.input[0]):
                    self.dynamic.update(n.output)
            elif any(i in self.dynamic for i in _node_inputs(n)):
                self.dynamic.update(n.output)

    def _static_shape(self, name):
        shp = self.shapes.get(name)
        return shp if shp is not None and all(d > 0 for d in shp) else None

    def value(self, name):
        import numpy as np
        from onnx import helper, numpy_helper
        from onnx.reference import ReferenceEvaluator
        if name in self.values:
            return self.values[name]
        if name in self.init:
            val = numpy_helper.to_array(self.init[name])
        elif name in self.dynamic or name not in self.prod:
            raise ValueError(f"{name} depends on the input image")
        else:
            node = self.prod[name]
            if node.op_type == "Shape" and node.input[0] in self.dynamic:
                attrs = {a.name: a.i for a in node.attribute}
                val = np.array(self._static_shape(node.input[0])[attrs.get("start", 0):attrs.get("end", None)], dtype=np.int64)
            else:
                ins = {i: np.asarray(self.value(i)) for i in _node_inputs(node)}
                mini = helper.make_model(helper.make_graph(
                    [node], "fold",
                    [helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(v.dtype), None) for k, v in ins.items()],
                    [helper.make_empty_tensor_value_info(o) for o in node.output if o]),
                    opset_imports=list(self.model.opset_import))
                outs = ReferenceEvaluator(mini).run(None, ins)
                for o, v in zip([o for o in node.output if o], outs):
                    self.values[o] = np.asarray(v)
                val = self.values[name]
        self.values[name] = val
        return val


def fix_sequence_ops(src, dst):
    """Rewrite the sequence operators TensorRT cannot parse. Returns the number of nodes rewritten.

    SplitToSequence(keepdims=0) + SequenceAt(i)        (torch.unbind) -> Gather(i)
    SplitToSequence(split=sizes) + SequenceAt(i)       (torch.split)  -> Split with constant sizes,
                                                       or constants when the data does not depend on the image
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    model = onnx.load(src)
    g = model.graph
    seqs = {}
    for n in g.node:
        if n.op_type == "SplitToSequence":
            attrs = {a.name: a.i for a in n.attribute}
            split = n.input[1] if len(n.input) > 1 and n.input[1] != "" else None
            seqs[n.output[0]] = {"data": n.input[0], "axis": attrs.get("axis", 0), "keepdims": attrs.get("keepdims", 1),
                                 "split": split, "name": n.name or n.output[0], "outs": {}}
    if not seqs:
        return 0
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    folder = _Folder(model)
    for s in seqs.values():
        if s["split"] is None:
            if s["keepdims"] != 0:
                sys.exit(f"cannot rewrite {s['name']} (keepdims=1 without split). Use backend roboflow_http for this model.")
            continue
        try:
            sizes = np.atleast_1d(folder.value(s["split"])).astype(np.int64)
        except ValueError as e:
            sys.exit(f"cannot rewrite {s['name']}: {e}. Use backend roboflow_http for this model.")
        if sizes.size < 2:
            sys.exit(f"cannot rewrite {s['name']}: scalar split. Use backend roboflow_http for this model.")
        s["sizes"] = sizes
        try:
            data = np.asarray(folder.value(s["data"]))
            s["chunks"] = np.split(data, np.cumsum(sizes)[:-1], axis=s["axis"])
        except ValueError:
            pass                              # data depends on the image: keep a Split node

    nodes, fixed = [], 0
    for n in g.node:
        if n.op_type == "SplitToSequence" and n.output[0] in seqs:
            s = seqs[n.output[0]]
            if "sizes" in s and "chunks" not in s:
                nodes.append(s)               # placeholder: the Split node is made once its outputs are known
            continue
        if n.op_type == "SequenceAt" and n.input[0] in seqs:
            s = seqs[n.input[0]]
            if "sizes" in s:
                try:
                    i = int(folder.value(n.input[1])) % len(s["sizes"])
                except ValueError as e:
                    sys.exit(f"cannot rewrite {n.name}: {e}. Use backend roboflow_http for this model.")
                if "chunks" in s:
                    g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(s["chunks"][i]), n.output[0]))
                else:
                    s["outs"][i] = n.output[0]
            else:
                nodes.append(helper.make_node("Gather", [s["data"], n.input[1]], list(n.output), axis=s["axis"], name=n.name + "_gather"))
            fixed += 1
            continue
        if any(i in seqs for i in n.input):
            sys.exit(f"sequence used by unsupported node {n.op_type}: use backend roboflow_http for this model")
        nodes.append(n)
    for k, n in enumerate(nodes):
        if isinstance(n, dict):
            size_name = n["name"] + "_sizes"
            g.initializer.append(numpy_helper.from_array(n["sizes"], size_name))
            outs = [n["outs"].get(i, f"{n['name']}_unused_{i}") for i in range(len(n["sizes"]))]
            nodes[k] = helper.make_node("Split", [n["data"], size_name], outs, axis=n["axis"], name=n["name"] + "_split")
    # drop what no longer contributes to the outputs
    needed, kept = {o.name for o in g.output}, []
    for n in reversed(nodes):
        if any(o in needed for o in n.output):
            kept.append(n)
            needed.update(i for i in n.input if i)
    kept.reverse()
    unused = [i for i in g.initializer if i.name not in needed]
    for i in unused:
        g.initializer.remove(i)
    del g.node[:]
    g.node.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return fixed


def fp16_matmul_islands(src, dst):
    """FP32 graph in which only the MatMul nodes (and their weights) run in FP16. Returns their number.

    For trtexec --stronglyTyped: TensorRT then follows the types written in the graph. In a ViT
    the MatMul nodes are almost all of the computation, so the speed is that of an FP16 engine,
    while normalisation, softmax and the element-wise operations keep the FP32 accuracy.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    model = onnx.load(src)
    g = model.graph
    init = {i.name: i for i in g.initializer}
    nodes, half, count = [], set(), 0
    for n in g.node:
        if n.op_type != "MatMul":
            nodes.append(n)
            continue
        ins = []
        for k, i in enumerate(n.input):
            if i in init:
                if i not in half:
                    g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(init[i]).astype(np.float16), i + "_fp16"))
                    half.add(i)
                ins.append(i + "_fp16")
            else:
                nodes.append(helper.make_node("Cast", [i], [f"{n.output[0]}_in{k}_fp16"], to=TensorProto.FLOAT16, name=f"{n.name}_in{k}_fp16"))
                ins.append(f"{n.output[0]}_in{k}_fp16")
        nodes.append(helper.make_node("MatMul", ins, [n.output[0] + "_fp16"], name=n.name))
        nodes.append(helper.make_node("Cast", [n.output[0] + "_fp16"], [n.output[0]], to=TensorProto.FLOAT, name=n.name + "_fp32"))
        count += 1
    used = {i for n in nodes for i in n.input}
    for i in [i for i in g.initializer if i.name not in used]:
        g.initializer.remove(i)
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="engine name, e.g. lip_det_da2vm_35")
    ap.add_argument("--model-id", required=True, help="Roboflow model id, e.g. big400-lip-insp-before-cleaning-da2vm/35")
    ap.add_argument("--onnx", default=None, help="ONNX file (default: Roboflow cache or models/onnx/<name>.onnx)")
    ap.add_argument("--download", action="store_true",
                    help="only fetch the weights through the local Roboflow server and stop (build in a second run)")
    ap.add_argument("--api-url", default="http://localhost:9001")
    ap.add_argument("--precision", choices=["auto", "fp16", "mixed", "fp32"], default="auto",
                    help="auto: fp16 for detectors, mixed for classifiers (ViT: plain FP16 changes the answers). "
                         "mixed = MatMul in FP16, everything else FP32. fp32 = reference, slow")
    ap.add_argument("--force", action="store_true", help="rebuild even if the engine exists")
    args = ap.parse_args()

    onnx_dir, eng_dir, log_dir = (os.path.join(ROOT, "models", d) for d in ("onnx", "engines", "logs"))
    for d in (onnx_dir, eng_dir, log_dir):
        os.makedirs(d, exist_ok=True)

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
    if args.download:
        # the server now holds the model in memory: building next to it is how the Jetson runs out of RAM
        print(f"weights saved in {local}\nnow: docker stop inference-server, then run again without --download")
        return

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
    prec = args.precision if args.precision != "auto" else ("mixed" if meta["arch"] == "classifier" else "fp16")
    engine = os.path.join(eng_dir, f"{args.name}.{prec}.engine")
    if os.path.exists(engine) and not args.force:
        sys.exit(f"{engine} exists (use --force to rebuild)")

    build_onnx = local
    fixed_path = os.path.join(onnx_dir, f"{args.name}.trt.onnx")
    n = fix_sequence_ops(local, fixed_path)
    if n:
        print(f"rewrote {n} sequence operators for TensorRT -> {os.path.basename(fixed_path)}")
        build_onnx = fixed_path
    if prec == "mixed":
        mixed_path = os.path.join(onnx_dir, f"{args.name}.mixed.onnx")
        n = fp16_matmul_islands(build_onnx, mixed_path)
        print(f"mixed precision: {n} MatMul nodes in FP16, the rest in FP32 -> {os.path.basename(mixed_path)}")
        build_onnx = mixed_path

    # the graphs rewritten above are no longer needed: give their memory back before the build,
    # which fails with "out of memory" when this process still holds ~1 GB of them
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    free = mem_available_mb()
    if free < 2500:
        sys.exit(f"only {free} MB of RAM available: the build needs ~3 GB. Stop the Roboflow container "
                 f"(docker stop inference-server) and the vision service, then retry.")

    cmd = ["nice", "-n", "10", "taskset", "-c", "0-3", TRTEXEC, f"--onnx={build_onnx}", f"--saveEngine={engine}.tmp",
           "--memPoolSize=workspace:2048M", "--duration=3"] + {"fp16": ["--fp16"], "mixed": ["--stronglyTyped"], "fp32": []}[prec]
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
