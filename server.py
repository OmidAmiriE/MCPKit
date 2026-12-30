"""An MCP server over stdio: one JSON-RPC message per line, standard library only.

    StdioServer(registry, setup=..., image_max_side=..., errors={...}).serve()

- Nothing can break the protocol: the server writes to a private copy of stdout, and stdout itself (print(),
  C libraries, child processes) goes to stderr. It also reads from a private copy of stdin and gives the process
  an empty stdin: on Windows, starting a process waits while another thread reads the stdin pipe, which would
  stall every subprocess a tool starts (another program, say) until the client's next message.
- setup() runs once, before the first tools/list or tools/call, so initialize answers at once even when
  the tools need a slow start (models, say). It may add the tools to the registry.
- Calls run off the reading thread, so ping and cancellation are answered during a long call.
  concurrent=False (default) runs calls one at a time, in order; True runs each at once in its own thread,
  for tools that guard their own state (such as a server whose wait() must not hold up another call).
- Errors: bad arguments and ToolError come back as the tool's error text; exceptions listed in errors
  ({type: fn(exc) -> Result or text}) get their own reply; any other exception is logged to stderr and
  answered "Server error: Type: message".
- after_call hooks may change a result (pinned notices, nudges); log (a CallLog) records every call.
"""
import json
import os
import queue
import sys
import threading
import time
import traceback

from .registry import Result, clip, image_block

SUPPORTED = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")   # newest first

_current = threading.local()
_real_out = None
_real_in = None


def guard_stdout():
    """Keep stdout for the protocol only: returns a private binary copy of it, and from now on everything else written
    to stdout (print(), C libraries, child processes that inherit it) goes to stderr. serve() does this itself; call it
    earlier, before importing modules that print at import time."""
    global _real_out
    if _real_out is None:
        sys.stdout.flush()
        try:
            _real_out = open(os.dup(1), "wb")   # os.dup gives a handle children don't inherit
            os.dup2(2, 1)                        # fd 1, and on Windows the process's standard output, is now stderr
        except (OSError, AttributeError, ValueError):   # no real fd 1 (embedded, tests): fall back to Python's own stream
            _real_out = sys.stdout.buffer
        sys.stdout = sys.stderr
    return _real_out


def private_stdin():
    """A private binary copy of stdin for the protocol; the process's own stdin becomes empty (NUL), so child
    processes neither read the client's messages nor wait on the pipe (see the module doc)."""
    global _real_in
    if _real_in is None:
        try:
            _real_in = open(os.dup(0), "rb")
            nul = os.open(os.devnull, os.O_RDONLY)
            os.dup2(nul, 0)
            os.close(nul)
            sys.stdin = open(os.devnull, "r")
        except (OSError, AttributeError, ValueError):
            _real_in = sys.stdin.buffer
    return _real_in


def progress(done, total=None, message=None):
    """From inside a tool: tell the client how far a long call has got (sent only if the client asked for progress)."""
    call = getattr(_current, "call", None)
    if call is None or call["token"] is None:
        return
    params = {"progressToken": call["token"], "progress": done}
    if total is not None:
        params["total"] = total
    if message:
        params["message"] = str(message)
    call["server"].send({"jsonrpc": "2.0", "method": "notifications/progress", "params": params})


class StdioServer:
    def __init__(self, registry, *, setup=None, on_close=None, concurrent=False, errors=None, after_call=(),
                 max_text=None, image_max_side=None, log=None, protocol_versions=SUPPORTED):
        self.registry, self.setup, self.on_close, self.concurrent = registry, setup, on_close, concurrent
        self.errors, self.after_call, self.max_text = dict(errors or {}), list(after_call), max_text
        self.image_max_side, self.log, self.versions = image_max_side, log, tuple(protocol_versions)
        self._out, self._out_lock = None, threading.Lock()
        self._ready, self._setup_lock, self._setup_error = False, threading.Lock(), None
        self._open, self._cancelled, self._ids_lock = set(), set(), threading.Lock()   # ids of calls not answered yet; those given up on
        self._threads = []
        self._jobs = queue.Queue()

    # ----- the wire -----
    def send(self, msg):
        data = (json.dumps(msg, default=str) + "\n").encode("utf-8")
        with self._out_lock:
            self._out.write(data)
            self._out.flush()

    def _reply(self, rid, result=None, error=None):
        if self._given_up(rid, over=True):   # no answer (spec: cancellation)
            return
        msg = {"jsonrpc": "2.0", "id": rid}
        if error is not None:
            msg["error"] = error
        else:
            msg["result"] = result
        self.send(msg)

    def _given_up(self, rid, over=False):
        """Has the client cancelled this call? over: the call ends here, so forget its id."""
        with self._ids_lock:
            given_up = rid in self._cancelled
            if over or given_up:
                self._open.discard(rid)
                self._cancelled.discard(rid)
            return given_up

    def serve(self, stdin=None, stdout=None):
        """Answer requests until stdin closes. stdin/stdout: binary streams (default: the process's own)."""
        stdin = stdin or private_stdin()
        saved = sys.stdout
        self._out = stdout or guard_stdout()
        worker = None
        if not self.concurrent:
            worker = threading.Thread(target=self._work, name="mcp-calls", daemon=True)
            worker.start()
        try:
            for raw in stdin:
                line = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, bytes) else raw.strip()
                if line:
                    try:
                        self._handle_line(line)
                    except Exception:   # one odd message must not end the server
                        traceback.print_exc(file=sys.stderr)
        finally:
            if worker is not None:
                self._drop_waiting()
                self._jobs.put(None)
                worker.join()
            for t in self._threads:
                t.join(timeout=30)
            if self.on_close and self._ready:
                try:
                    self.on_close()
                except Exception:
                    traceback.print_exc(file=sys.stderr)
            sys.stdout = saved

    def _handle_line(self, line):
        try:
            msg = json.loads(line)
        except ValueError:
            self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: not JSON"}})
            return
        if isinstance(msg, list):
            self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Batches are not supported"}})
            return
        if not isinstance(msg, dict) or "method" not in msg:
            return   # a response to something we never asked, or junk: nothing to answer
        method, params, rid = msg["method"], msg.get("params") or {}, msg.get("id")
        if isinstance(rid, (dict, list)):
            self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request: an id is a string or a number"}})
            return
        if not isinstance(params, dict):
            if "id" in msg:
                self._reply(rid, error={"code": -32602, "message": "Invalid params: an object is expected"})
            return
        if "id" not in msg:   # a notification
            if method == "notifications/cancelled":
                with self._ids_lock:
                    if params.get("requestId") in self._open:   # else it is answered already: nothing to give up
                        self._cancelled.add(params["requestId"])
            return
        if method == "initialize":
            asked = params.get("protocolVersion")
            res = {"protocolVersion": asked if asked in self.versions else self.versions[0],
                   "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": self.registry.name, "version": str(self.registry.version)}}
            if self.registry.instructions:
                res["instructions"] = self.registry.instructions
            self._reply(rid, res)
        elif method == "ping":
            self._reply(rid, {})
        elif method in ("tools/list", "tools/call"):
            job = (rid, method, params)
            with self._ids_lock:
                self._open.add(rid)
            if self.concurrent:
                t = threading.Thread(target=self._run_job, args=(job,), name=f"mcp-{rid}", daemon=True)
                self._threads = [x for x in self._threads if x.is_alive()] + [t]
                t.start()
            else:
                self._jobs.put(job)
        else:
            self._reply(rid, error={"code": -32601, "message": f"Method not found: {method}"})

    def _drop_waiting(self):
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                return

    def _work(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if not self._given_up(job[0]):
                self._run_job(job)

    # ----- the work -----
    def _ensure_setup(self):
        with self._setup_lock:
            if self._ready or self._setup_error:
                return
            try:
                if self.setup:
                    self.setup()
                self._ready = True
            except (Exception, SystemExit) as e:   # sys.exit() would only end this thread, and leave every call unanswered
                traceback.print_exc(file=sys.stderr)
                self._setup_error = f"{type(e).__name__}: {str(e)[:300]}"

    def _run_job(self, job):
        """Do one job and answer it. Whatever goes wrong, the client gets an answer and the calls after it still run."""
        try:
            self._do_job(job)
        except Exception as e:   # a reply that can't be written as JSON, say
            traceback.print_exc(file=sys.stderr)
            why = f"the reply could not be sent ({type(e).__name__}: {str(e)[:300]})"
            try:
                if job[1] == "tools/call":
                    self._reply(job[0], self.content(Result(f"Server error: the tool ran, but {why}.", is_error=True)))
                else:
                    self._reply(job[0], error={"code": -32603, "message": f"Server error: {why}"})
            except Exception:   # the client is gone
                traceback.print_exc(file=sys.stderr)

    def _do_job(self, job):
        rid, method, params = job
        self._ensure_setup()
        if self._setup_error:
            if method == "tools/list":
                self._reply(rid, error={"code": -32603, "message": f"The server could not start: {self._setup_error}"})
            else:
                self._reply(rid, self.content(Result(f"Server error: the tools could not start ({self._setup_error}).", is_error=True)))
            return
        if method == "tools/list":
            self._reply(rid, {"tools": self.registry.mcp_tools()})
            return
        name, args = params.get("name"), params.get("arguments") or {}
        meta = params.get("_meta")
        token = meta.get("progressToken") if isinstance(meta, dict) else None
        _current.call = {"server": self, "token": token, "id": rid, "name": name}
        t0 = time.perf_counter()
        try:
            result = self.call(name, args)
        finally:
            _current.call = None
        if self.log is not None:
            try:
                self.log.write(name, args, result, time.perf_counter() - t0)
            except Exception:
                traceback.print_exc(file=sys.stderr)
        self._reply(rid, self.content(result))

    def call(self, name, args):
        """One tool call as a Result, with the error rules and after_call hooks applied."""
        try:
            result = self.registry.call(name, args)
        except (Exception, SystemExit) as e:
            handler = next((fn for typ, fn in self.errors.items() if isinstance(e, typ)), None)
            if handler is not None:
                out = handler(e)
                result = out if isinstance(out, Result) else Result(str(out), is_error=True)
            else:
                traceback.print_exc(file=sys.stderr)
                result = Result(f"Server error: {type(e).__name__}: {str(e)[:300]}", is_error=True)
        for hook in self.after_call:
            try:
                changed = hook(name, args, result)
                if changed is not None:
                    result = changed
            except Exception:
                traceback.print_exc(file=sys.stderr)
        return result

    def content(self, result):
        """A Result as an MCP tools/call result."""
        blocks = []
        if result.text or not result.images:
            blocks.append({"type": "text", "text": clip(result.text, self.max_text, "end")})
        for img in result.images:
            try:
                blocks.append(image_block(img, self.image_max_side))
            except Exception as e:
                blocks.append({"type": "text", "text": f"[a picture could not be sent: {type(e).__name__}: {e}]"})
        out = {"content": blocks, "isError": result.is_error}
        if result.structured is not None:
            out["structuredContent"] = result.structured
        return out
