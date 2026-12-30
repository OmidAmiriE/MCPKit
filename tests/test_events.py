"""events: one stream format, written by our loops, converted from agy, read back by claude_code.Stream."""
import io
import json

from mcpkit import events
from mcpkit.claude_code import Stream


def test_writer_events_read_back_like_claude_codes_own():
    out = io.StringIO()
    w = events.Writer(out, model="local-model")
    w.init(servers={"house": "connected"})
    w.assistant(text="Turning left.", tool_uses=[events.tool_use("c1", "mcp__house__set_controls", {"contrast": -0.2})],
                usage=events.usage(1200, 30), msg_id="local-1")
    w.tool_results([("c1", "moved", False)])
    w.compacted()
    w.result("done", turns=1, cost_usd=0.0, debrief="fine")
    s = Stream().feed_all(out.getvalue())
    assert s.model == "local-model" and s.server_status("house") == "connected"
    assert s.tool_calls("house") == [{"id": "c1", "name": "set_controls", "arguments": json.dumps({"contrast": -0.2})}]
    assert s.texts == ["Turning left."] and s.last_context() == (1200, 1) and len(s.compactions) == 1
    assert s.result["debrief"] == "fine" and not s.is_error
    got = events.summary([json.loads(l) for l in out.getvalue().splitlines()], "house")
    assert got["model"] == "local-model" and got["turns"] == 1 and got["error"] is None and got["server_status"] == "connected"


def test_summary_of_a_run_without_a_result_is_an_error():
    assert events.summary([{"type": "system", "subtype": "init", "model": "m"}])["error"] == "no result"
    assert events.summary([{"type": "result", "is_error": True, "result": "usage limit"}])["error"] == "usage limit"


AGY = [
    {"event": "init", "conversation_id": "conv1", "init": {"model": "gemini-x", "tools": ["call_mcp_tool"]}},
    {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE", "step_type": "user_input"}},
    {"event": "step_update", "step_update": {"step_index": 1, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Start"}},
    {"event": "step_update", "step_update": {"step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "ing.",
                                             "usage": {"input_tokens": 900, "output_tokens": 10, "thinking_tokens": 5, "cache_read_tokens": 100}}},
    {"event": "step_update", "step_update": {"step_index": 2, "state": "ACTIVE", "step_type": "tool", "tool_name": "call_mcp_tool",
                                             "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "house_house", "ToolName": "wait", "Arguments": {"seconds": 5}}}}},
    {"event": "step_update", "step_update": {"step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "call_mcp_tool",
                                             "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "house_house", "ToolName": "wait", "Arguments": {"seconds": 5}}}}},
    {"event": "result", "result": {"conversation_id": "conv1", "status": "SUCCESS", "response": "Finished.", "num_turns": 1, "duration_seconds": 12.5}},
]


def test_agy_streams_become_the_common_format():
    out = events.from_agy(AGY, "house")
    s = Stream()
    for ev in out:
        s._take(ev)
    assert s.model == "gemini-x" and s.session_id == "conv1" and s.texts == ["Starting."]
    assert s.tool_calls("house") == [{"id": "agy-2", "name": "wait", "arguments": json.dumps({"seconds": 5})}]
    assert s.result["result"] == "Finished." and s.result["num_turns"] == 2 and s.result["agy_turns"] == 1 and not s.is_error   # 1 reply + 1 tool call
    msg = next(e for e in out if e["type"] == "assistant")["message"]
    assert msg["usage"] == {"input_tokens": 900, "output_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 0}
    bad = events.from_agy(AGY[:-1] + [{"event": "result", "result": {"status": "ERROR", "error": "quota"}}], "house")
    assert events.summary(bad, "house")["error"] == "quota"


def test_words_survive_a_pipe_that_is_not_utf8():
    import io
    for encoding in ("cp1252", "utf-8"):
        raw = io.BytesIO()
        f = io.TextIOWrapper(raw, encoding=encoding)
        events.Writer(f).assistant(text="3\u00b0 \u2192 \U0001f6e9 \ud83d")
        got = json.loads(raw.getvalue().decode("utf-8"))
        assert got["message"]["content"][0]["text"] == "3\u00b0 \u2192 \U0001f6e9 \ud83d"


def test_agy_tool_results_are_kept():
    def done(step, state="DONE", **info):
        return {"event": "step_update", "step_update": {"step_index": step, "state": state, "step_type": "tool", "tool_info": {
            "name": "call_mcp_tool", "parameters": {"ToolName": "wait", "ServerName": "x", "Arguments": {}}, **info}}}
    out = events.from_agy([done(1, output="NOW 5 C"), done(2), done(3, "ERROR", error="refused")], server="house")
    results = [b for e in out if e["type"] == "user" for b in e["message"]["content"]]
    assert results[0]["content"] == "NOW 5 C" and "file" in results[1]["content"]
    assert results[2]["content"] == "refused" and [r["is_error"] for r in results] == [False, False, True]


def test_effort_reads_the_same_for_a_local_and_a_paid_run():
    t = events.Totals()
    t.add({"prompt_tokens": 9000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 8000}}, 4.0)
    t.add({"prompt_tokens": 9500, "completion_tokens": 100}, 2.0)   # no word about a cache: all of it was read
    t.add(None, 10.0)                                              # a failed call: only its time
    assert (t.calls, t.prompt, t.cached, t.output, t.seconds) == (2, 18500, 8000, 300, 16.0)
    local = events.summary([{"type": "result", "usage": t.usage(), "total_cost_usd": 0.0, "duration_ms": 60000, "duration_api_ms": 16000}])
    assert local["tokens"] == {"read": 18500, "cached": 8000, "written": 300}
    assert events.spent(local) == "read 18k tokens (8.0k from cache), wrote 300, 60 s (16 s waiting for the model)"
    paid = events.summary([{"type": "result", "total_cost_usd": 0.2946, "duration_ms": 744000, "usage": {
        "input_tokens": 280, "cache_creation_input_tokens": 436421, "cache_read_input_tokens": 5731412, "output_tokens": 239446}}])
    assert events.spent(paid) == "$0.29, read 6.2M tokens (5.7M from cache), wrote 239k, 12.4 min"
    agy = events.tokens({"input_tokens": 900, "output_tokens": 10, "thinking_tokens": 5, "cache_read_tokens": 100})
    assert agy == {"read": 1000, "cached": 100, "written": 10}   # the thinking is part of the output
    assert events.spent(events.summary([])) == "no figures" and events.spent({"cost_usd": 0.004}) == "$0.0040"
    assert [events.short(n) for n in (0, 999, 1000, 9949, 9950, 999499, 999500, 12345678)] == ["0", "999", "1.0k", "9.9k", "10k", "999k", "1.0M", "12M"]
