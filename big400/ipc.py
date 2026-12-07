# -*- coding: utf-8 -*-
"""
Internal link between the orchestrator and the vision service.

Newline-delimited JSON over a Unix stream socket. It replaces the trigger/result
files in /tmp: messages are delivered as events (no polling) and every trigger and
result carries the cycle number, so a late answer can never be taken for the
answer of the following cycle.

    orchestrator -> vision   {"type": "trigger", "cycle": 12, "stations": ["lip", "body", "body_cl"]}
    vision -> orchestrator   {"type": "result", "cycle": 12, "station": "lip", "status": "OK", "frames": 31, ...}
    vision -> orchestrator   {"type": "status", "stations": {"lip": {"ready": true, "state": "READY"}, ...}}

Only the standard library is used here.
"""
import json
import logging
import os
import socket
import threading
import time

log = logging.getLogger("big400.ipc")


def _send(sock, lock, msg):
    data = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
    with lock:
        sock.sendall(data)


def _read_lines(sock, on_message):
    """Blocking read loop; returns when the peer closes the connection."""
    buf = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            return
        buf += chunk
        while True:
            i = buf.find(b"\n")
            if i < 0:
                break
            line, buf = buf[:i], buf[i + 1:]
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                log.warning("discarding malformed message: %r", line[:120])
                continue
            on_message(msg)


class IpcServer:
    """Vision side. Accepts any number of clients (the orchestrator, a monitor...)."""

    def __init__(self, path, on_message):
        self.path = path
        self._on_message = on_message
        self._clients = {}          # socket -> send lock
        self._lock = threading.Lock()
        self._srv = None

    def start(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(self.path)
        os.chmod(self.path, 0o660)
        self._srv.listen(4)
        threading.Thread(target=self._accept_loop, name="ipc-accept", daemon=True).start()

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            with self._lock:
                self._clients[conn] = threading.Lock()
            log.info("client connected (%d total)", len(self._clients))
            threading.Thread(target=self._client_loop, args=(conn,), name="ipc-client", daemon=True).start()

    def _client_loop(self, conn):
        try:
            _read_lines(conn, self._on_message)
        except OSError:
            pass
        finally:
            with self._lock:
                self._clients.pop(conn, None)
            try:
                conn.close()
            except OSError:
                pass
            log.info("client disconnected")

    def broadcast(self, msg):
        with self._lock:
            clients = list(self._clients.items())
        for conn, lock in clients:
            try:
                _send(conn, lock, msg)
            except OSError:
                pass

    def close(self):
        try:
            self._srv.close()
        except Exception:
            pass
        try:
            os.unlink(self.path)
        except OSError:
            pass


class IpcClient:
    """Orchestrator side. Reconnects forever; `connected` tells whether the link is up."""

    def __init__(self, path, on_message, on_link=None, retry_s=0.5):
        self.path = path
        self._on_message = on_message
        self._on_link = on_link
        self._retry_s = retry_s
        self._sock = None
        self._send_lock = threading.Lock()
        self.connected = False

    def start(self):
        threading.Thread(target=self._run, name="ipc-link", daemon=True).start()

    def _set_link(self, up):
        if self.connected != up:
            self.connected = up
            log.info("vision link %s", "UP" if up else "DOWN")
            if self._on_link:
                self._on_link(up)

    def _run(self):
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.path)
            except OSError:
                s.close()
                time.sleep(self._retry_s)
                continue
            self._sock = s
            self._set_link(True)
            try:
                _read_lines(s, self._on_message)
            except OSError:
                pass
            self._sock = None
            self._set_link(False)
            try:
                s.close()
            except OSError:
                pass
            time.sleep(self._retry_s)

    def send(self, msg):
        s = self._sock
        if s is None:
            return False
        try:
            _send(s, self._send_lock, msg)
            return True
        except OSError:
            return False
