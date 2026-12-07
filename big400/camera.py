# -*- coding: utf-8 -*-
"""
Camera access.

HikCamera   Hikrobot USB3 camera through the MVS SDK, selected by SERIAL NUMBER (the
            enumeration index changes when a cable is moved or a camera re-enumerates).
            Free-run acquisition with the "latest image only" strategy: grab() always
            returns the newest frame and never a backlog.
ReplayCamera  Frames from image files, for tests without hardware.

Both return single-channel uint8 images (Mono8). The stations work in grey as long as
possible: a 10 MP frame is 10 MB in grey and 30 MB in BGR.
"""
import glob
import logging
import os
import sys
import time
from ctypes import POINTER, byref, c_int, cast, memset, sizeof, string_at

import cv2
import numpy as np

log = logging.getLogger("big400.camera")

MVS_PY = "/opt/MVS/Samples/aarch64/Python/MvImport"
PIXEL_MONO8 = 0x01080001
GRAB_LATEST_ONLY = 1          # MV_GrabStrategy_LatestImagesOnly

_mvs = None


def _load_mvs():
    """Import the MVS wrapper lazily so that tests with ReplayCamera need no SDK."""
    global _mvs
    if _mvs is None:
        if MVS_PY not in sys.path:
            sys.path.append(MVS_PY)
        import MvCameraControl_class as m   # noqa: E402
        m.MvCamera.MV_CC_Initialize()
        _mvs = m
    return _mvs


def _cstr(arr):
    return bytes(arr).split(b"\0", 1)[0].decode(errors="replace")


def list_cameras():
    """[(index, serial, model, user_name)] of the cameras the SDK can see."""
    m = _load_mvs()
    dl = m.MV_CC_DEVICE_INFO_LIST()
    if m.MvCamera.MV_CC_EnumDevices(m.MV_GIGE_DEVICE | m.MV_USB_DEVICE, dl) != 0:
        return [], dl
    out = []
    for i in range(dl.nDeviceNum):
        info = cast(dl.pDeviceInfo[i], POINTER(m.MV_CC_DEVICE_INFO)).contents
        if info.nTLayerType == m.MV_USB_DEVICE:
            u = info.SpecialInfo.stUsb3VInfo
            out.append((i, _cstr(u.chSerialNumber), _cstr(u.chModelName), _cstr(u.chUserDefinedName)))
        else:
            g = info.SpecialInfo.stGigEInfo
            out.append((i, _cstr(g.chSerialNumber), _cstr(g.chModelName), _cstr(g.chUserDefinedName)))
    return out, dl


class CameraError(RuntimeError):
    pass


class HikCamera:
    def __init__(self, serial, fps=25.0, exposure_us=10000.0, gain=0.0):
        self.serial = str(serial)
        self.fps = float(fps)
        self.exposure_us = float(exposure_us)
        self.gain = float(gain)
        self._cam = None
        self._m = None
        self.info = {}

    # -- lifecycle ---------------------------------------------------------
    def open(self):
        m = self._m = _load_mvs()
        cams, dl = list_cameras()
        idx = next((i for i, serial, _, _ in cams if serial == self.serial), None)
        if idx is None:
            raise CameraError(f"camera with serial {self.serial} not found (visible: {[c[1] for c in cams]})")
        dev = cast(dl.pDeviceInfo[idx], POINTER(m.MV_CC_DEVICE_INFO)).contents
        cam = m.MvCamera()
        if cam.MV_CC_CreateHandle(dev) != 0:
            raise CameraError(f"{self.serial}: create handle failed")
        ret = cam.MV_CC_OpenDevice(m.MV_ACCESS_Exclusive, 0)
        if ret != 0:
            cam.MV_CC_DestroyHandle()
            raise CameraError(f"{self.serial}: open failed 0x{ret & 0xffffffff:x} (already open by another process?)")
        try:
            cam.MV_CC_SetEnumValue("TriggerMode", m.MV_TRIGGER_MODE_OFF)
            cam.MV_CC_SetEnumValue("PixelFormat", PIXEL_MONO8)
            cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            cam.MV_CC_SetFloatValue("AcquisitionFrameRate", self.fps)
            cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            cam.MV_CC_SetFloatValue("ExposureTime", self.exposure_us)
            cam.MV_CC_SetEnumValue("GainAuto", 0)
            cam.MV_CC_SetFloatValue("Gain", self.gain)
            # newest frame only: never inspect an image that waited in a queue
            ret = m.MvCamCtrldll.MV_CC_SetGrabStrategy(cam.handle, c_int(GRAB_LATEST_ONLY))
            if ret != 0:
                log.warning("%s: latest-only grab strategy not available (0x%x)", self.serial, ret & 0xffffffff)
            if cam.MV_CC_StartGrabbing() != 0:
                raise CameraError(f"{self.serial}: start grabbing failed")
        except Exception:
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()
            raise
        self._cam = cam
        self.info = {"serial": self.serial, "fps_resulting": self._get_float("ResultingFrameRate"),
                     "exposure_us": self._get_float("ExposureTime"), "gain": self._get_float("Gain")}
        log.info("%s open: %s", self.serial, self.info)

    def _get_float(self, key):
        m = self._m
        v = m.MVCC_FLOATVALUE()
        memset(byref(v), 0, sizeof(v))
        return round(v.fCurValue, 2) if self._cam.MV_CC_GetFloatValue(key, v) == 0 else None

    def close(self):
        cam, self._cam = self._cam, None
        if cam is None:
            return
        for fn in (cam.MV_CC_StopGrabbing, cam.MV_CC_CloseDevice, cam.MV_CC_DestroyHandle):
            try:
                fn()
            except Exception:
                pass

    @property
    def is_open(self):
        return self._cam is not None

    # -- acquisition -------------------------------------------------------
    def grab(self, timeout_ms=200):
        """Newest frame as (gray uint8 HxW, host_timestamp_s) or None on timeout/error."""
        cam, m = self._cam, self._m
        if cam is None:
            return None
        st = m.MV_FRAME_OUT()
        memset(byref(st), 0, sizeof(st))
        if cam.MV_CC_GetImageBuffer(st, int(max(1, timeout_ms))) != 0:
            return None
        try:
            fi = st.stFrameInfo
            if fi.enPixelType != PIXEL_MONO8:
                raise CameraError(f"{self.serial}: unexpected pixel type 0x{fi.enPixelType:x}")
            w, h = fi.nWidth, fi.nHeight
            img = np.frombuffer(string_at(st.pBufAddr, w * h), dtype=np.uint8).reshape(h, w)
            return img, fi.nHostTimeStamp / 1000.0
        finally:
            cam.MV_CC_FreeImageBuffer(st)


class ReplayCamera:
    """Plays image files (grey) at a fixed rate. `path` is a file, a directory or a glob."""

    def __init__(self, path, fps=25.0):
        self.fps = float(fps)
        self.path = path
        self._frames = []
        self._i = 0
        self._t_next = 0.0
        self.info = {}

    def open(self):
        p = os.path.expanduser(self.path)
        files = sorted(glob.glob(os.path.join(p, "*")) if os.path.isdir(p) else glob.glob(p))
        self._frames = [f for f in (cv2.imread(x, cv2.IMREAD_GRAYSCALE) for x in files) if f is not None]
        if not self._frames:
            raise CameraError(f"replay: no images in {self.path}")
        self.info = {"replay": self.path, "frames": len(self._frames), "fps": self.fps}
        log.info("replay camera open: %s", self.info)

    def close(self):
        self._frames = []

    @property
    def is_open(self):
        return bool(self._frames)

    def grab(self, timeout_ms=200):
        if not self._frames:
            return None
        now = time.monotonic()
        if now < self._t_next:
            time.sleep(min(self._t_next - now, timeout_ms / 1000.0))
        self._t_next = max(self._t_next, time.monotonic() - 1.0 / self.fps) + 1.0 / self.fps
        img = self._frames[self._i % len(self._frames)]
        self._i += 1
        return img, time.time()


def make_camera(cam_cfg):
    if cam_cfg.get("replay"):
        return ReplayCamera(cam_cfg["replay"], fps=cam_cfg.get("fps", 25.0))
    return HikCamera(cam_cfg["serial"], fps=cam_cfg["fps"], exposure_us=cam_cfg["exposure_us"], gain=cam_cfg["gain"])


if __name__ == "__main__":      # python -m big400.camera  -> list the cameras the SDK can see
    for index, serial, model, user_name in list_cameras()[0]:
        print(f"index {index}: serial {serial}  model {model}  name '{user_name}'")
