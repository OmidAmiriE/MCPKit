"""LocalLoop end to end: a stand-in OpenAI-compatible model (in this process) driving sample_server.py."""
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mcpkit import events
from mcpkit.claude_code import Stream
from mcpkit.events import Writer
from mcpkit.local_loop import LocalLoop, LocalTool, trim

SAMPLE = str(Path(__file__).with_name("sample_server.py"))


def call(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args) if not isinstance(args, str) else args}}


def stand_in(script, fail_first=0):
    seen, state = [], {"fails": fail_first}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if state["fails"]:
                state["fails"] -= 1
                self.send_response(503); self.end_headers(); return
            seen.append(body)
            n = sum(1 for b in seen if b.get("tools")) - 1
            msg = script[min(n, len(script) - 1)] if body.get("tools") else {"content": "debrief words"}
            data = json.dumps({"choices": [{"message": {"role": "assistant", **msg}}], "usage": {"prompt_tokens": 500 + n, "completion_tokens": 7},
                               "timings": {"predicted_per_second": 50.0, "prompt_per_second": 900.0, "cache_n": 12}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def loop(url, out, **kw):
    return LocalLoop(url=url, model="stand-in", server=[sys.executable, SAMPLE], server_name="sample", system="sys", prompt="go",
                     events=Writer(out), **kw)


def test_a_session_runs_tools_and_writes_the_common_format():
    script = [{"content": "Moving.", "tool_calls": [call(1, "set_controls", {"brightness": 0.1}), call(2, "think", {"on": True})]},
              {"content": "", "tool_calls": [call(3, "picture", {}), call(4, "fail", {}), call(5, "set_controls", "{bad json")]},
              {"content": "All done."}]
    srv, seen = stand_in(script)
    out = io.StringIO()
    think = LocalTool("think", "Think harder.", {"type": "object", "properties": {"on": {"type": "boolean"}}},
                      lambda args, lp: setattr(lp, "thinking", bool(args.get("on"))) or "thinking on")
    end = loop(f"http://127.0.0.1:{srv.server_port}/v1", out, local_tools=[think], debrief="How did it go?").run()
    srv.shutdown()
    assert end["result"] == "All done." and end["debrief"] == "debrief words" and end["num_turns"] == 3 and not end["is_error"]
    s = Stream().feed_all(out.getvalue())
    assert [c["name"] for c in s.tool_calls("sample")] == ["set_controls", "think", "picture", "fail", "set_controls"]
    results = [c for e in out.getvalue().splitlines() for c in (json.loads(e).get("message") or {}).get("content") or [] if c.get("type") == "tool_result"]
    assert [r["is_error"] for r in results] == [False, False, False, True, True]   # the last call was cut-off JSON: not run
    assert results[0]["content"].startswith("brightness=0.1") and results[1]["content"] == "thinking on"
    assert seen[1]["chat_template_kwargs"] == {"enable_thinking": True}   # the local tool switched thinking on for the next turn
    third = seen[2]["messages"]
    assert third[-1]["role"] == "user" and third[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert [m["role"] for m in third[-5:-1]] == ["assistant", "tool", "tool", "tool"]
    assert json.loads(out.getvalue().splitlines()[1])["timings"] == {"gen_tps": 50.0, "prompt_tps": 900.0, "cached": 12}
    assert "tools" not in seen[-1] and seen[-1]["messages"][-1]["content"] == "How did it go?"


def test_a_failed_model_call_is_tried_again_then_reported():
    srv, seen = stand_in([{"content": "fine"}], fail_first=1)
    out = io.StringIO()
    end = loop(f"http://127.0.0.1:{srv.server_port}/v1", out, retry_wait=0).run()
    assert end["result"] == "fine" and not end["is_error"] and len(seen) == 1
    srv.shutdown()
    end = loop("http://127.0.0.1:9/v1", io.StringIO(), retry_wait=0, tries=2).run()   # nothing listens there
    assert end["is_error"] and end["result"].startswith("local LLM error: model failed 2 times")


def test_a_local_run_reports_its_tokens_and_time():
    def usage(prompt, cached, out):
        return {"prompt_tokens": prompt, "completion_tokens": out, "prompt_tokens_details": {"cached_tokens": cached}}
    replies = [({"tool_calls": [call(1, "pick", {"view": "back"})]}, usage(1000, 0, 50)), ({"content": "Done."}, usage(1100, 1000, 20)),
               ({"content": "debrief"}, usage(1200, 1100, 300))]
    out = io.StringIO()
    lp = loop("http://unused", out, debrief="How did it go?", tries=1)

    def reply(body):
        msg, u = replies.pop(0)
        time.sleep(0.1)
        return {"choices": [{"message": {"role": "assistant", **msg}}], "usage": u}
    lp.model_call._post = reply
    end = lp.run()
    assert end["debrief"] == "debrief" and end["num_turns"] == 2
    assert end["usage"] == events.usage(1100, 70, 1000)   # the debrief is left out, as Claude's is: a call of its own
    assert 200 <= end["duration_api_ms"] <= end["duration_ms"]
    first = json.loads(out.getvalue().splitlines()[1])
    assert first["seconds"] >= 0.1 and first["message"]["usage"] == events.usage(1000, 50, 0)


def test_a_failed_run_still_reports_what_it_used():
    lp = loop("http://unused", io.StringIO(), tries=1)

    def reply(body):
        time.sleep(0.05)
        raise OSError("gone")
    lp.model_call._post = reply
    end = lp.run()
    assert end["is_error"] and end["usage"]["output_tokens"] == 0 and end["duration_api_ms"] >= 50


def test_trim_keeps_the_start_and_never_opens_with_an_orphan_result():
    msgs = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}, {"role": "tool"}] + \
           [{"role": r} for _ in range(6) for r in ("assistant", "tool", "tool")]
    out = trim(msgs, keep_tail=5)
    assert out[:4] == msgs[:4] and out[4]["role"] == "assistant" and len(out) == 4 + 3


def test_a_full_context_is_compacted_with_a_summary():
    script = [{"content": "", "tool_calls": [call(i, "set_controls", {"brightness": 0.01 * i})]} for i in range(1, 6)] + [{"content": "Done."}]
    srv, seen = stand_in(script)
    out = io.StringIO()
    lp = loop(f"http://127.0.0.1:{srv.server_port}/v1", out, context=600, compact_at=0.5, keep_tail=2)
    end = lp.run()
    srv.shutdown()
    asked = [b for b in seen if not b.get("tools")]
    assert asked and asked[0]["messages"][-1]["content"].startswith("Your conversation is getting long")
    assert asked[0]["chat_template_kwargs"] == {"enable_thinking": False} and asked[0]["max_tokens"] <= 700
    later = [b for b in seen if b.get("tools")][-1]["messages"]
    assert later[0]["content"] == "sys" and any(m.get("content") == "Summary of your earlier work (written by you):\ndebrief words" for m in later)
    assert lp.compactions >= 1 and not end["is_error"]
    ev = [json.loads(l) for l in out.getvalue().splitlines()]
    meta = next(e for e in ev if e.get("subtype") == "compact_boundary")["compact_metadata"]
    assert meta["summary"] == "debrief words" and meta["trigger"] == "auto" and meta["pre_tokens"] > 300


def test_it_gives_up_after_replies_without_tool_calls():
    srv, seen = stand_in([{"content": "Hmm."}])
    out = io.StringIO()
    end = loop(f"http://127.0.0.1:{srv.server_port}/v1", out, nudge="Call a tool.", give_up_after=3).run()
    srv.shutdown()
    assert end["num_turns"] == 3 and len([b for b in seen if b.get("tools")]) == 3


def test_repeated_reads_fold_before_the_next_call():
    script = [{"content": "", "tool_calls": [call(1, "pick", {"view": "front"})]}, {"content": "", "tool_calls": [call(2, "pick", {"view": "front"})]},
              {"content": "Done."}]
    srv, seen = stand_in(script)
    end = loop(f"http://127.0.0.1:{srv.server_port}/v1", io.StringIO(), read_only=("pick",)).run()
    srv.shutdown()
    last = [b for b in seen if b.get("tools")][-1]["messages"]
    tools = [m["content"] for m in last if m["role"] == "tool"]
    assert tools[0] == "[same result as a later identical call]" and tools[1].strip() and tools[1] != tools[0] and not end["is_error"]


def test_compaction_does_not_repeat_when_the_start_alone_is_big():
    script = [{"content": "", "tool_calls": [call(i, "set_controls", {"brightness": 0.01 * i})]} for i in range(1, 9)] + [{"content": "Done."}]
    srv, seen = stand_in(script)
    lp = LocalLoop(url=f"http://127.0.0.1:{srv.server_port}/v1", model="stand-in", server=[sys.executable, SAMPLE], server_name="sample",
                   system="s" * 1500, prompt="go", events=Writer(io.StringIO()), context=1000, compact_at=0.4)
    lp.run()
    srv.shutdown()
    assert lp.compactions == 1      # the system prompt alone is over the limit: one summary, not one per turn


def test_odd_calls_are_answered_and_stay_paired():
    a, b = call(1, "pick", {"view": "front"}), call(2, "pick", {"view": "back"})
    a.pop("id"), b.pop("id")
    think = LocalTool("think", "d", {"type": "object"}, lambda args, lp: args["on"])
    srv, seen = stand_in([{"content": "", "tool_calls": [a, b]}, {"content": "", "tool_calls": [call(3, "think", {}), call(4, "think", "[1]")]},
                          {"content": "", "tool_calls": [call(5, "set_controls", '{"brightness": 0.1')]}, {"content": "end"}])
    end = loop(f"http://127.0.0.1:{srv.server_port}/v1", io.StringIO(), local_tools=[think]).run()
    srv.shutdown()
    m = seen[-1]["messages"]
    ids = [c["id"] for x in m for c in x.get("tool_calls") or []]
    assert end["result"] == "end" and len(set(ids)) == 5 and ids == [x["tool_call_id"] for x in m if x["role"] == "tool"]
    texts = [x["content"] for x in m if x["role"] == "tool"]
    assert "think failed (KeyError" in texts[2] and "must be an object" in texts[3] and "not valid JSON" in texts[4]
    for x in m:
        for c in x.get("tool_calls") or []:
            json.loads(c["function"]["arguments"])


def test_compaction_keeps_calls_with_their_results_and_one_summary():
    script = ([{"content": "", "tool_calls": [call(1, "pick", {"view": "front"}), call(2, "pick", {"view": "back"})]}]
              + [{"content": "", "tool_calls": [call(i, "set_controls", {"brightness": 0.1})]} for i in range(3, 12)] + [{"content": "end"}])
    srv, seen = stand_in(script)
    lp = loop(f"http://127.0.0.1:{srv.server_port}/v1", io.StringIO(), context=600, compact_at=0.5, keep_tail=6)
    real = lp.too_long
    lp.too_long = lambda: lp.turns in (4, 8) or (real() and False)
    lp.run()
    srv.shutdown()
    for body in seen:
        m = body["messages"]
        assert [c["id"] for x in m for c in x.get("tool_calls") or []] == [x["tool_call_id"] for x in m if x["role"] == "tool"]
        assert sum(str(x.get("content")).startswith("Summary of your earlier work") for x in m) <= 1
    assert lp.compactions == 2


def test_the_next_compaction_comes_before_the_context_is_full():
    lp = loop("http://127.0.0.1:1/v1", io.StringIO(), context=32768, compact_at=0.73)
    lp.next_compact = float("inf")
    lp.step(None, {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 28000}})
    assert lp.next_compact < 32768 * 0.95
    lp.next_compact, lp.prompt_tokens, lp.sent = 0, 20000, len(lp.messages)
    assert not lp.too_long()
    lp.messages.append({"role": "tool", "tool_call_id": "x", "content": "r" * 40000})   # one long result
    assert lp.too_long()


def test_a_dead_tool_server_ends_the_run(tmp=None):
    import tempfile
    root = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.py"
        f.write_text("import os, sys\nsys.path.insert(0, sys.argv[1])\nfrom mcpkit import Registry\nr = Registry('s')\n"
                     "@r.tool()\ndef die() -> str:\n    'Dies.'\n    os._exit(3)\nr.run()\n", encoding="utf-8")
        srv, seen = stand_in([{"content": "", "tool_calls": [call(1, "die", {})]}])
        lp = loop(f"http://127.0.0.1:{srv.server_port}/v1", io.StringIO(), max_turns=6)
        lp.server = [sys.executable, str(f), root]
        end = lp.run()
        srv.shutdown()
    assert end["is_error"] and end["num_turns"] == 1 and "tool server stopped" in end["result"]
