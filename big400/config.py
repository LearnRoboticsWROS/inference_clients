# -*- coding: utf-8 -*-
"""Configuration: one YAML file for the orchestrator and the vision service.

Search order: explicit --config path, $BIG400_CONFIG, <repo>/config/big400.yaml.
Relative paths inside the file are resolved against the repository root.
"""
import copy
import logging
import logging.handlers
import os
import socket

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "config", "big400.yaml")

DEFAULTS = {
    "site": "nice",
    "log_dir": "~/big400_logs",
    "ipc": {"socket": "/tmp/big400/vision.sock"},
    "orchestrator": {
        "bind_ip": "0.0.0.0",
        "bind_port": 5020,
        "cycle_timeout_s": 4.0,
        "ack_timeout_s": 1.0,
        "stations": ["lip", "body", "body_cl"],
        "status_stale_s": 3.0,
    },
    "roboflow": {"api_url": "http://localhost:9001", "api_key_env": "ROBOFLOW_API_KEY"},
    "upload": {
        "enabled": True,
        "bucket": "bewtr-bottle-defect-validation",
        "region": "eu-north-1",
        "spool_dir": "~/big400_spool",
        "spool_max_mb": 2000,
        "queue_max": 64,
        "jpeg_quality": 92,
        "connect_timeout_s": 3.0,
        "read_timeout_s": 15.0,
    },
    "preview": {"enabled": True, "dir": "/dev/shm/big400", "live_fps": 5, "live_max_w": 800},
    "data_dir": "~/big400_data",           # recorded cycles, captured photos, sessions, labelled dataset
    "record": {"enabled": False, "stations": ["lip"], "keep_cycles": 200, "min_free_gb": 15, "max_frames": 120, "every": {}},
    "console": {"bind_ip": "0.0.0.0", "port": 8080, "judged": ["lip"],
                "kinds": ["crack", "too_dirty", "object_inside", "other"], "label_classes": [], "rows": 60, "kind_stations": {}},
    "dataset": {"upload": True, "prefix": "dataset", "upload_delay_s": 120},
    "models": {},
    "stations": {},
}

STATION_DEFAULTS = {
    "enabled": True,
    "window_s": 3.0,
    "min_frames": 1,
    "early_exit_on_nok": True,
    "min_defect_frames": 1,
    "capture_start_s": 0.0,
    "capture_stop_s": 0.0,
    "capture_max_frames": 60,
    "capture_every": 1,
    "infer_max_w": 1280,
    "roi": None,
    "save_on_defect": True,
    "force_upload": False,
    "camera": {"serial": None, "fps": 25.0, "exposure_us": 10000.0, "gain": 0.0, "replay": None},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve(path):
    """Expand ~ and make repo-relative paths absolute."""
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load(path=None):
    path = path or os.environ.get("BIG400_CONFIG") or DEFAULT_PATH
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, raw)
    cfg["_path"] = path
    for name, st in list(cfg["stations"].items()):
        cfg["stations"][name] = _merge(STATION_DEFAULTS, st)
    _validate(cfg)
    return cfg


def _validate(cfg):
    errors = []
    for name, st in cfg["stations"].items():
        if not st["enabled"]:
            continue
        if st.get("type") not in ("detect", "lip_cascade"):
            errors.append(f"stations.{name}.type must be 'detect' or 'lip_cascade'")
        cam = st["camera"]
        if not cam.get("serial") and not cam.get("replay"):
            errors.append(f"stations.{name}.camera needs 'serial' (or 'replay' for tests)")
        for key in ("detector", "classifier"):
            m = st.get(key)
            if m and m not in cfg["models"]:
                errors.append(f"stations.{name}.{key}: model '{m}' is not defined under models")
        if not st.get("detector"):
            errors.append(f"stations.{name}.detector is required")
        if st.get("type") == "lip_cascade" and not st.get("classifier"):
            errors.append(f"stations.{name}.classifier is required for lip_cascade")
        if st["window_s"] >= cfg["orchestrator"]["cycle_timeout_s"]:
            errors.append(f"stations.{name}.window_s ({st['window_s']}) must be shorter than "
                          f"orchestrator.cycle_timeout_s ({cfg['orchestrator']['cycle_timeout_s']})")
    for name, m in cfg["models"].items():
        if m.get("backend") not in ("tensorrt", "roboflow_http"):
            errors.append(f"models.{name}.backend must be 'tensorrt' or 'roboflow_http'")
        if m.get("task") not in ("detect", "classify"):
            errors.append(f"models.{name}.task must be 'detect' or 'classify'")
    if errors:
        raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errors))


def roboflow_api_key(cfg):
    env = cfg["roboflow"]["api_key_env"]
    key = os.environ.get(env, "").strip()
    if not key:
        raise RuntimeError(f"environment variable {env} is not set (see config/secrets.env.example)")
    return key


def setup_logging(cfg, name):
    """Console (journald when run by systemd) + rotating file in log_dir."""
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-5s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        log_dir = resolve(cfg["log_dir"])
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(os.path.join(log_dir, f"{name}.log"),
                                                  maxBytes=10_000_000, backupCount=5)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s"))
        root.addHandler(fh)
    except OSError as e:
        root.warning("file logging disabled: %s", e)
    for noisy in ("pymodbus", "botocore", "boto3", "urllib3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def sd_notify(state):
    """Minimal systemd notification (READY=1, WATCHDOG=1, STATUS=...). No-op outside systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr[0] == "@":
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(state.encode(), addr)
    except OSError:
        pass
