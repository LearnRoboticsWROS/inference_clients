#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PLC simulator for the BIG400 inspection handshake (Modbus TCP client).

Plays the PLC side of the protocol against the orchestrator (legacy or v2):

    write START=1  ->  wait READY=1  ->  read results  ->  write ACK=1  ->  wait READY=0

and reports the START->READY latency per cycle. Use it to validate a change
without the real PLC and to compare two versions on the same machine.

Runs with the orchestrator venv (needs only pymodbus 2.5.3):

    .venv-orch/bin/python tools/plc_sim.py --port 5020 --cycles 20

Register map: see big400/protocol.py (40001..40009 are the original ones).
"""
import argparse
import json
import statistics
import sys
import time

from pymodbus.client.sync import ModbusTcpClient

HR_START, HR_ACK, HR_BUSY, HR_READY, HR_ERROR = 0, 1, 2, 3, 4
HR_LIP, HR_BODY, HR_BODY_CL, HR_ERR_CODE = 5, 6, 7, 8
# v2 extension (read as zeros on the legacy orchestrator)
HR_HEARTBEAT, HR_SYS_STATUS, HR_CYCLE_COUNT = 9, 10, 11
HR_CYCLE_ID_IN, HR_CYCLE_ID_ECHO, HR_LAST_CYCLE_MS = 12, 13, 14
HR_FRAMES_LIP, HR_FRAMES_BODY, HR_FRAMES_BODY_CL = 15, 16, 17
N_READ = 22

RES = {0: "UNK", 1: "OK", 2: "NOK"}


def read_block(cli, unit):
    rr = cli.read_holding_registers(0, N_READ, unit=unit)
    if rr.isError():
        raise RuntimeError(f"modbus read error: {rr}")
    return rr.registers


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser(description="BIG400 PLC simulator (Modbus TCP client)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--unit", type=int, default=1)
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--poll-ms", type=float, default=10.0, help="PLC polling period while waiting READY")
    ap.add_argument("--pause-s", type=float, default=0.5, help="pause between cycles")
    ap.add_argument("--cycle-timeout-s", type=float, default=15.0)
    ap.add_argument("--no-ack", action="store_true", help="do not write ACK (tests the ack timeout path)")
    ap.add_argument("--wait-ready-bits", type=int, default=0,
                    help="v2 only: wait until (SYS_STATUS & bits) == bits before the first cycle")
    ap.add_argument("--json", default=None, help="write per-cycle records to this file")
    args = ap.parse_args()

    cli = ModbusTcpClient(args.host, port=args.port, timeout=2.0)
    if not cli.connect():
        print(f"cannot connect to {args.host}:{args.port}", file=sys.stderr)
        return 2

    if args.wait_ready_bits:
        t0 = time.monotonic()
        while True:
            st = read_block(cli, args.unit)[HR_SYS_STATUS]
            if (st & args.wait_ready_bits) == args.wait_ready_bits:
                break
            if time.monotonic() - t0 > 180:
                print(f"system not ready after 180 s (SYS_STATUS=0x{st:04x})", file=sys.stderr)
                return 3
            time.sleep(0.2)
        print(f"system ready after {time.monotonic() - t0:.1f}s (SYS_STATUS=0x{st:04x})")

    records = []
    for i in range(1, args.cycles + 1):
        cycle_id = i & 0xFFFF
        cli.write_register(HR_CYCLE_ID_IN, cycle_id, unit=args.unit)
        t0 = time.monotonic()
        cli.write_register(HR_START, 1, unit=args.unit)
        regs = None
        timed_out = False
        while True:
            regs = read_block(cli, args.unit)
            if regs[HR_READY] == 1:
                break
            if time.monotonic() - t0 > args.cycle_timeout_s:
                timed_out = True
                break
            time.sleep(args.poll_ms / 1000.0)
        latency_ms = (time.monotonic() - t0) * 1000.0
        rec = dict(
            cycle=i, latency_ms=round(latency_ms, 1), plc_timeout=timed_out,
            lip=RES.get(regs[HR_LIP], regs[HR_LIP]), body=RES.get(regs[HR_BODY], regs[HR_BODY]),
            body_cl=RES.get(regs[HR_BODY_CL], regs[HR_BODY_CL]),
            error=regs[HR_ERROR], err_code=regs[HR_ERR_CODE],
            frames=[regs[HR_FRAMES_LIP], regs[HR_FRAMES_BODY], regs[HR_FRAMES_BODY_CL]],
            id_echo=regs[HR_CYCLE_ID_ECHO], srv_ms=regs[HR_LAST_CYCLE_MS],
        )
        records.append(rec)
        print(f"cycle {i:3d}: {latency_ms:7.0f} ms  LIP={rec['lip']:3} BODY={rec['body']:3} BODY_CL={rec['body_cl']:3} "
              f"ERROR={rec['error']} ERR_CODE={rec['err_code']} frames={rec['frames']}"
              + ("  << PLC-side timeout" if timed_out else ""), flush=True)

        if not args.no_ack:
            cli.write_register(HR_ACK, 1, unit=args.unit)
        t1 = time.monotonic()
        while time.monotonic() - t1 < 5.0:
            if read_block(cli, args.unit)[HR_READY] == 0:
                break
            time.sleep(args.poll_ms / 1000.0)
        time.sleep(args.pause_s)

    cli.close()

    lat = [r["latency_ms"] for r in records if not r["plc_timeout"]]
    n_err = sum(1 for r in records if r["error"])
    n_unk = sum(1 for r in records if "UNK" in (r["lip"], r["body"], r["body_cl"]))
    print("-" * 78)
    print(f"cycles={len(records)}  with ERROR={n_err}  with at least one UNK result={n_unk}")
    if lat:
        print(f"START->READY latency ms: min={min(lat):.0f} p50={pct(lat, 50):.0f} p95={pct(lat, 95):.0f} "
              f"max={max(lat):.0f} stdev={statistics.pstdev(lat):.0f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(records, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
