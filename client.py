"""A small MCP client over stdio: start a server process, list its tools, call them. Standard library only.

    with StdioClient([python, "server.py"]) as c:
        c.tools()                      # MCP tool dicts
        c.call("wait", {"seconds": 1}) # the tools/call result: {"content": [...], "isError": ...}
        c.text(result)                 # its text blocks joined

Used by the tests and smoke checks, and by any loop that drives a server itself (a local model).
"""
import itertools
import json
import os
import queue
import subprocess
import threading

from .server import SUPPORTED


class ServerError(RuntimeError):
    pass


class StdioClient:
    def __init__(self, command, env=None, cwd=None, timeout=60, protocol_version=SUPPORTED[0], name="mcpkit-client"):
        self.command, self.env, self.cwd, self.timeout = list(command), env, cwd, timeout
        self.protocol_version, self.name = protocol_version, name
        self.proc, self.stderr, self.notifications, self.server_info = None, [], [], None
        self._ids, self._waiting, self._lock = itertools.count(1), {}, threading.Lock()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env=None if self.env is None else {**os.environ, **self.env}, cwd=self.cwd)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: self.stderr.extend(l.decode("utf-8", "replace") for l in self.proc.stderr),
                         daemon=True).start()
        try:
            self.server_info = self.request("initialize", {"protocolVersion": self.protocol_version, "capabilities": {},
                                                           "clientInfo": {"name": self.name, "version": "1"}})
            self.notify("notifications/initialized")
        except BaseException:   # "with" never reaches __exit__ then: don't leave the process behind
            self.close(timeout=2)
            raise
        return self.server_info

    def alive(self, wait=0.5):
        """Is the server process still running? (Waits a moment, for one that is just going down.)"""
        try:
            self.proc.wait(timeout=wait)
            return False
        except subprocess.TimeoutExpired:
            return True

    def _read(self):
        for raw in self.proc.stdout:
            try:
                msg = json.loads(raw)
            except ValueError:
                self.notifications.append({"junk": raw.decode("utf-8", "replace")})
                continue
            if not isinstance(msg, dict):
                self.notifications.append({"junk": msg})
            elif "id" in msg and ("result" in msg or "error" in msg):
                with self._lock:
                    box = self._waiting.pop(msg["id"], None)
                if box is not None:
                    box.put(msg)
            else:
                self.notifications.append(msg)
        with self._lock:   # the server is gone: wake everyone still waiting
            for box in self._waiting.values():
                box.put({"error": {"code": -1, "message": "server closed: " + "".join(self.stderr[-15:])}})
            self._waiting.clear()

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def notify(self, method, params=None):
        self.send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def request(self, method, params=None, timeout=None, raw=False):
        rid = next(self._ids)
        box = queue.Queue()
        with self._lock:
            self._waiting[rid] = box
        try:
            self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        except (OSError, ValueError) as exc:   # the pipe is closed
            with self._lock:
                self._waiting.pop(rid, None)
            raise ServerError(f"{method}: the server is gone ({exc}): " + "".join(self.stderr[-15:])) from None
        try:
            msg = box.get(timeout=timeout or self.timeout)
        except queue.Empty:
            with self._lock:
                self._waiting.pop(rid, None)
            raise TimeoutError(f"{method}: no answer in {timeout or self.timeout} s")
        if raw:
            return msg
        if "error" in msg:
            raise ServerError(f"{method}: {msg['error'].get('message')}")
        return msg["result"]

    def tools(self):
        return self.request("tools/list")["tools"]

    def call(self, name, arguments=None, timeout=None, progress_token=None):
        params = {"name": name, "arguments": arguments or {}}
        if progress_token is not None:
            params["_meta"] = {"progressToken": progress_token}
        return self.request("tools/call", params, timeout=timeout)

    @staticmethod
    def text(result):
        return "\n".join(b["text"] for b in result.get("content", []) if b.get("type") == "text")

    def close(self, timeout=20):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
