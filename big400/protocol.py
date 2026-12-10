# -*- coding: utf-8 -*-
"""
BIG400 <-> PLC protocol: Modbus TCP holding registers.

Jetson = Modbus TCP server, PLC (Delta) = client.

Registers 40001..40009 are the ORIGINAL map (orchestrator_modbus_deamon_hr.py) and keep
exactly the same meaning, so the existing PLC program works unchanged.
Registers 40010.. are an optional, read-only extension for diagnostics and safety.

Index = 0-based protocol address (40001 -> 0).
"""

# ---------------------------------------------------------------- original map
HR_START = 0        # 40001  PLC -> Jetson   1 = start an inspection cycle (consumed by the Jetson)
HR_ACK = 1          # 40002  PLC -> Jetson   1 = results read, reset
HR_BUSY = 2         # 40003  Jetson -> PLC   1 = cycle running
HR_READY = 3        # 40004  Jetson -> PLC   1 = results valid
HR_ERROR = 4        # 40005  Jetson -> PLC   1 = at least one result is not valid
HR_LIP = 5          # 40006  0 = UNK, 1 = OK, 2 = NOK
HR_BODY = 6         # 40007  0 = UNK, 1 = OK, 2 = NOK
HR_BODY_CL = 7      # 40008  0 = UNK, 1 = OK, 2 = NOK
HR_ERR_CODE = 8     # 40009  0 = none, 2 = timeout, 3 = client (vision) failure, 4 = inference failure

# ---------------------------------------------------------------- v2 extension
HR_HEARTBEAT = 9        # 40010  increments every 100 ms while the orchestrator is alive
HR_SYS_STATUS = 10      # 40011  bit mask, see ST_* below
HR_CYCLE_COUNT = 11     # 40012  cycles executed since start (wraps at 65535)
HR_CYCLE_ID_IN = 12     # 40013  PLC -> Jetson, optional: bottle / cycle id written before START
HR_CYCLE_ID_ECHO = 13   # 40014  copy of 40013 latched at START, published with the results
HR_LAST_CYCLE_MS = 14   # 40015  START -> READY time of the last cycle, ms
HR_FRAMES_LIP = 15      # 40016  frames inspected in the last cycle
HR_FRAMES_BODY = 16     # 40017
HR_FRAMES_BODY_CL = 17  # 40018
HR_CODE_LIP = 18        # 40019  detailed station code, see SC_* below
HR_CODE_BODY = 19       # 40020
HR_CODE_BODY_CL = 20    # 40021
HR_PROTOCOL_VERSION = 21  # 40022  = PROTOCOL_VERSION

N_REGISTERS = 64
PROTOCOL_VERSION = 2

# results (40006..40008)
RES_UNK, RES_OK, RES_NOK = 0, 1, 2

# error codes (40009) - same values as the original orchestrator
ERR_NONE, ERR_TIMEOUT, ERR_CLIENT, ERR_INFER = 0, 2, 3, 4

# SYS_STATUS bits (40011)
ST_VISION_LINK = 0x0001   # vision service connected to the orchestrator
ST_LIP_READY = 0x0002     # camera open + model warm
ST_BODY_READY = 0x0004
ST_BODY_CL_READY = 0x0008
ST_ALL_READY = 0x0010     # every configured station ready: safe to send START

# station detail codes (40019..40021)
SC_NONE = 0
SC_OK = 1
SC_NOK = 2
SC_TIMEOUT = 3        # no answer from the station within the cycle timeout
SC_CAMERA = 4         # no frame from the camera during the window
SC_INFERENCE = 5      # frames grabbed but none could be inspected
SC_NOT_READY = 6      # station not ready (starting, camera lost, model not loaded)
SC_NO_LINK = 7        # vision service not connected

STATIONS = ("lip", "body", "body_cl")
RESULT_REG = {"lip": HR_LIP, "body": HR_BODY, "body_cl": HR_BODY_CL}
FRAMES_REG = {"lip": HR_FRAMES_LIP, "body": HR_FRAMES_BODY, "body_cl": HR_FRAMES_BODY_CL}
CODE_REG = {"lip": HR_CODE_LIP, "body": HR_CODE_BODY, "body_cl": HR_CODE_BODY_CL}
READY_BIT = {"lip": ST_LIP_READY, "body": ST_BODY_READY, "body_cl": ST_BODY_CL_READY}

# station status strings used on the internal link (vision -> orchestrator)
S_OK, S_NOK, S_ERR_CAMERA, S_ERR_INFER, S_ERR_NOT_READY = "OK", "NOK", "ERR_CAMERA", "ERR_INFER", "ERR_NOT_READY"
S_BUSY = "BUSY"       # answer to a manual trigger from the console while a cycle is running

STATUS_TO_RESULT = {S_OK: RES_OK, S_NOK: RES_NOK}
STATUS_TO_CODE = {S_OK: SC_OK, S_NOK: SC_NOK, S_ERR_CAMERA: SC_CAMERA,
                  S_ERR_INFER: SC_INFERENCE, S_ERR_NOT_READY: SC_NOT_READY}
# detail code -> legacy error code (40009); when several stations fail the highest priority wins
CODE_TO_ERR = {SC_TIMEOUT: ERR_TIMEOUT, SC_CAMERA: ERR_CLIENT, SC_NOT_READY: ERR_CLIENT,
               SC_NO_LINK: ERR_CLIENT, SC_INFERENCE: ERR_INFER}
ERR_PRIORITY = (ERR_CLIENT, ERR_INFER, ERR_TIMEOUT)
