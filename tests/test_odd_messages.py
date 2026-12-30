"""A server that meets odd messages, or whose setup or tool exits, still answers."""
import contextlib
import io
import json
import queue
import sys
import tempfile
import threading
from pathlib import Path

from mcpkit import Registry, Result, StdioServer
from mcpkit.client import ServerError, StdioClient

ROOT = str(Path(__file__).resolve().parents[2])
SAMPLE = str(Path(__file__).with_name("sample_server.py"))


def test_params_that_are_not_an_object():
    with StdioClient([sys.executable, SAMPLE], timeout=8) as c:
        assert c.request("tools/call", [1], raw=True)["error"]["code"] == -32602
        c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": [1]}})
        assert c.tools()


def test_setup_and_tools_that_exit():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.py"
        f.write_text("import sys\nsys.path.insert(0, sys.argv[1])\nfrom mcpkit import Registry\nr = Registry('s')\n"
                     "@r.tool()\ndef leave() -> str:\n    'Exits.'\n    sys.exit('bye')\n"
                     "def setup():\n    if sys.argv[2] == 'exit': raise SystemExit('no hints file')\nr.run(setup=setup)\n", encoding="utf-8")
        with StdioClient([sys.executable, str(f), ROOT, "exit"], timeout=8) as c:
            try:
                c.tools()
            except ServerError as exc:
                assert "no hints file" in str(exc)
            else:
                raise AssertionError("no error")
        with StdioClient([sys.executable, str(f), ROOT, "run"], timeout=8) as c:
            assert "bye" in c.text(c.call("leave")) and c.call("leave")["isError"]


class Talk:
    """A server in this process, one message at a time: say() sends one, hear() waits for the next reply."""

    def __init__(self, reg, **options):
        self.said, self.heard, self.server = queue.Queue(), queue.Queue(), StdioServer(reg, **options)
        self.thread = threading.Thread(target=self.server.serve, args=(iter(self.said.get, None), self), daemon=True)
        self.thread.start()

    def write(self, data):
        self.heard.put(json.loads(data))

    def flush(self):
        pass

    def say(self, method, rid=None, **params):
        self.said.put((json.dumps({"jsonrpc": "2.0", "method": method, **({} if rid is None else {"id": rid}), "params": params}) + "\n").encode())

    def hear(self):
        return self.heard.get(timeout=5)

    def end(self):
        self.said.put(None)
        self.thread.join(5)
        assert not self.thread.is_alive()


def house():
    reg = Registry("house")
    loop = {}
    loop["loop"] = loop
    reg.add("fine", "", None, lambda a: "ok")
    reg.add("loop", "", None, lambda a: Result("x", structured=loop))
    reg.add("odd_keys", "", None, lambda a: Result("x", structured={(1, 2): 3}))
    return reg


def test_a_reply_that_is_not_json_does_not_stop_the_calls_after_it():
    for concurrent in (False, True):
        with contextlib.redirect_stderr(io.StringIO()):
            t = Talk(house(), concurrent=concurrent)
            for rid, name in enumerate(("loop", "odd_keys")):
                t.say("tools/call", rid, name=name)
                r = t.hear()
                assert r["id"] == rid and r["result"]["isError"] and "the tool ran, but the reply could not be sent" in r["result"]["content"][0]["text"]
            t.say("tools/call", 5, name="fine", _meta="not an object")
            assert t.hear()["result"]["content"][0]["text"] == "ok"
            t.say("tools/call", [6], name="fine")
            r = t.hear()
            assert r["id"] is None and r["error"]["code"] == -32600
            t.say("tools/call", 7, name="fine")
            assert t.hear()["id"] == 7
            t.end()


def test_a_tool_list_that_is_not_json_gets_an_error():
    reg = house()
    reg.add("bad", "", {"type": "object", "properties": {(1, 2): {}}}, lambda a: "ok")
    with contextlib.redirect_stderr(io.StringIO()):
        t = Talk(reg)
        t.say("tools/list", 1)
        assert t.hear()["error"]["code"] == -32603
        t.say("tools/call", 2, name="fine")
        assert t.hear()["id"] == 2
        t.end()


def test_only_calls_that_still_run_can_be_cancelled():
    for concurrent in (False, True):
        reg, started, go = house(), threading.Event(), threading.Event()
        reg.add("slow", "", None, lambda a: started.set() or go.wait(5) and "late")
        t = Talk(reg, concurrent=concurrent)
        t.say("tools/call", 1, name="fine")
        assert t.hear()["id"] == 1
        t.say("notifications/cancelled", requestId=1)          # too late: it is answered already
        t.say("notifications/cancelled", requestId="never")
        t.say("tools/call", 1, name="fine")                    # the same id again is a new call
        assert t.hear()["id"] == 1
        t.say("tools/call", 2, name="slow")
        assert started.wait(5)
        t.say("tools/call", 3, name="fine")
        t.say("notifications/cancelled", requestId=2)
        t.say("ping", 4)
        first = [t.hear()["id"] for _ in range(2 if concurrent else 1)]
        assert sorted(first) == ([3, 4] if concurrent else [4])
        go.set()
        if not concurrent:
            assert t.hear()["id"] == 3                         # and nothing for 2
        t.end()
        assert t.heard.empty() and not t.server._open and not t.server._cancelled


def test_a_client_that_is_gone_does_not_keep_the_server():
    closed = []
    with contextlib.redirect_stderr(io.StringIO()):
        t = Talk(house(), on_close=lambda: closed.append(1))

        tried = queue.Queue()

        def gone(data):
            tried.put(json.loads(data)["id"])
            raise BrokenPipeError("gone")
        t.write = gone
        t.say("tools/call", 1, name="fine")
        t.say("tools/call", 2, name="fine")
        while tried.get(timeout=5) != 2:
            pass
        t.end()
    assert closed == [1]
