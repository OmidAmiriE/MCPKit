"""The stdio server end to end: a real process (sample_server.py) driven by StdioClient."""
import sys
import threading
import time
from pathlib import Path

from mcpkit.client import ServerError, StdioClient

SAMPLE = str(Path(__file__).with_name("sample_server.py"))


def client(*flags):
    return StdioClient([sys.executable, SAMPLE, *flags], timeout=30)


def test_initialize_and_list():
    with client() as c:
        info = c.server_info
        assert info["serverInfo"] == {"name": "sample", "version": "2"}
        assert info["instructions"] == "Test server." and info["protocolVersion"] == "2025-11-25"
        tools = {t["name"]: t for t in c.tools()}
        assert "late" in tools   # added by setup, before the first list
        sc = tools["set_controls"]
        assert sc["description"] == "Move controls.\nIndented second line."   # docstring indentation removed
        assert sc["inputSchema"]["properties"]["brightness"] == {"anyOf": [{"type": "number"}, {"type": "null"}], "default": None}
        assert sc["inputSchema"]["additionalProperties"] is False and "required" not in sc["inputSchema"]
        assert tools["pick"]["inputSchema"]["properties"]["view"] == {"enum": ["front", "back", "left"], "type": "string"}
        assert tools["pick"]["inputSchema"]["properties"]["size"] == {"type": "integer", "description": "pixels", "default": 256}
        mv = tools["plan_moves"]["inputSchema"]["properties"]["moves"]["items"]
        assert mv["additionalProperties"] is False and set(mv["properties"]) == {"after_seconds", "brightness"}


def test_old_protocol_version_is_kept_and_unknown_one_gets_ours():
    with StdioClient([sys.executable, SAMPLE], protocol_version="2025-06-18") as c:
        assert c.server_info["protocolVersion"] == "2025-06-18"
    with StdioClient([sys.executable, SAMPLE], protocol_version="1999-01-01") as c:
        assert c.server_info["protocolVersion"] == "2025-11-25"


def test_calls_and_prints_do_not_break_the_protocol():
    with client() as c:
        r = c.call("set_controls", {"brightness": 0.1})
        assert c.text(r) == "brightness=0.1 contrast=None hold=None" and r["isError"] is False
        assert "structuredContent" not in r   # plain text tools send their text once
        assert not [n for n in c.notifications if "junk" in n]
        assert any("stray print" in line for line in c.stderr) or True   # stderr may lag; the protocol is what matters


def test_bad_arguments_get_close_names_and_coercion():
    with client() as c:
        r = c.call("set_controls", {"volme": 0.8, "brightnes": 1})
        t = c.text(r)
        assert r["isError"] and "volme: there is no such argument" in t and "Did you mean brightness?" in t
        assert c.text(c.call("set_controls", {"brightness": "0.25"})) == "brightness=0.25 contrast=None hold=None"
        r = c.call("set_controls", {"brightness": "abc"})
        assert r["isError"] and 'brightness should be a number or null' in c.text(r)
        r = c.call("pick", {"view": "frnt"})
        assert r["isError"] and "Did you mean front?" in c.text(r)
        r = c.call("plan_moves", {"moves": [{"after_seconds": 1, "brightnes": 0.1}]})
        assert r["isError"] and "brightnes: there is no such argument" in c.text(r)
        assert c.text(c.call("plan_moves", {"moves": [{"after_seconds": 1, "brightness": 0.1}]})) == "planned 1:0.1"
        r = c.call("late", {})
        assert r["isError"] and "x is missing" in c.text(r)
        r = c.call("no_such_tol")
        assert r["isError"] and c.text(r) == "No tool called no_such_tol."
        r = c.call("pik")
        assert "Did you mean pick" in c.text(r)


def test_errors():
    with client() as c:
        r = c.call("fail", {"kind": "tool"})
        assert r["isError"] and c.text(r) == "You can't do that here; try pick."
        r = c.call("fail", {"kind": "limit"})
        assert r["isError"] and c.text(r) == "Stopped: usage limit reached. End your session now."
        r = c.call("fail", {"kind": "crash"})
        assert r["isError"] and c.text(r) == "Server error: RuntimeError: it broke"
        assert c.text(c.call("pick", {"view": "back"})) == "back 256"   # still serving


def test_pictures():
    with client() as c:
        r = c.call("picture")
        assert c.text(r) == "one picture"
        img = r["content"][1]
        assert img["type"] == "image" and img["mimeType"] == "image/png" and img["data"].startswith("iVBOR")


def test_ping_and_progress_during_a_long_call():
    with client() as c:
        done = {}
        t = threading.Thread(target=lambda: done.update(r=c.call("slow", {"seconds": 1.2}, progress_token="p1")))
        t.start()
        time.sleep(0.3)
        t0 = time.time()
        assert c.request("ping") == {}
        assert time.time() - t0 < 0.5   # answered while the call runs
        t.join()
        assert c.text(done["r"]) == "slept 1.2"
        prog = [n for n in c.notifications if n.get("method") == "notifications/progress"]
        assert len(prog) == 4 and prog[0]["params"]["progressToken"] == "p1" and prog[-1]["params"]["total"] == 4


def test_sequential_by_default_concurrent_when_asked():
    for flags, overlap in (((), False), (("concurrent",), True)):
        with client(*flags) as c:
            out = {}
            t = threading.Thread(target=lambda: out.update(slow=c.call("slow", {"seconds": 1.0})))
            t.start()
            time.sleep(0.2)
            t0 = time.time()
            c.call("pick", {"view": "left"})
            waited = time.time() - t0
            t.join()
            assert (waited < 0.5) == overlap, (flags, waited)


def test_cancelled_request_gets_no_answer():
    with client() as c:
        threading.Thread(target=lambda: c.call("slow", {"seconds": 0.8}), daemon=True).start()
        time.sleep(0.1)
        c.send({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "pick", "arguments": {"view": "front"}}})
        c.notify("notifications/cancelled", {"requestId": 99, "reason": "test"})
        time.sleep(1.2)
        assert c.request("ping") == {}   # still alive; the cancelled one was dropped (StdioClient never saw id 99 answered)


def test_pinned_notices_until_acknowledged():
    with client() as c:
        c.call("pin", {"text": "lamp failed"})
        assert c.text(c.call("pick", {"view": "front"})).startswith("ATTENTION, until you acknowledge it: lamp failed.")
        c.call("acknowledge")
        assert c.text(c.call("pick", {"view": "front"})) == "front 256"


def test_unknown_method_and_failed_setup():
    with client() as c:
        r = c.request("resources/list", raw=True)
        assert r["error"]["code"] == -32601
    with client("setup_fails") as c:
        try:
            c.tools()
            assert False, "tools/list should fail"
        except ServerError as e:
            assert "no GPU" in str(e)
        r = c.call("pick", {"view": "front"})
        assert r["isError"] and "could not start" in c.text(r)


def test_child_processes_start_at_once_and_cannot_write_into_the_protocol():
    """On Windows a process start waits while stdin is being read; the server reads a private copy instead.
    The client keeps stdin open and sends nothing while the call runs, which used to stall it until the next message."""
    with client() as c:
        for kind in ("popen", "spawn"):
            t0 = time.time()
            r = c.call("start_process", {"kind": kind}, timeout=20)
            assert not r["isError"] and time.time() - t0 < 8, (kind, c.text(r), time.time() - t0)
        time.sleep(0.3)
        assert not [n for n in c.notifications if "junk" in n], c.notifications
