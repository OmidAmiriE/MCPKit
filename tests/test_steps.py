"""steps: the record of each step of a finished run, from small made-up logs."""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from mcpkit import steps


@contextmanager
def saved(**files):
    with tempfile.TemporaryDirectory() as d:
        for name, rows in files.items():
            f = Path(d) / name.replace("__", "/")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        yield Path(d)


def at(second):
    return f"2026-01-01T00:00:{second:06.3f}Z"


def use(out, thinking=0, new=2, write=100, read=1000):
    return {"input_tokens": new, "output_tokens": out, "cache_creation_input_tokens": write, "cache_read_input_tokens": read,
            "output_tokens_details": {"thinking_tokens": thinking}}


def said(second, mid, usage, tool=None, stop="tool_use"):
    content = [{"type": "tool_use", "id": f"{mid}-{tool}", "name": tool, "input": {}}] if tool else [{"type": "text", "text": "x"}]
    return {"type": "assistant", "timestamp": at(second), "message": {"id": mid, "model": "claude-x", "content": content, "usage": usage, "stop_reason": stop}}


def given(second, text="tool result"):
    return {"type": "user", "timestamp": at(second), "message": {"role": "user", "content": text}}


SESSION = [
    given(0, "the prompt"),
    said(3, "m1", use(50, 20), "look"),
    given(3.5),                              # the first tool is done while the reply is still being written
    said(4, "m1", use(50, 20), "turn"),
    given(10),                               # six seconds inside a tool
    said(12, "m2", use(30), "look"),
    given(13),
    {"type": "system", "subtype": "compact_boundary", "uuid": "cut1", "timestamp": at(33), "compactMetadata": {"durationMs": 20000, "preTokens": 90000, "postTokens": 9000}},
    given(32.9, "the summary"),              # its row has an earlier time than the boundary
    {**said(33.5, "side", use(999)), "isSidechain": True},
    said(35, "m3", use(10), stop="end_turn"),
    given(40, "a debrief, please"),
    said(45, "m4", use(70), stop="end_turn"),
]
STREAM = [{"type": "system", "subtype": "init", "session_id": "s1"}] + [
    {"type": "assistant", "session_id": "s1", "message": {"id": m, "model": "claude-x", "content": [], "usage": use(1)}} for m in ("m1", "m1", "m2", "m3")] + [
    {"type": "system", "subtype": "compact_boundary", "uuid": "cut1", "session_id": "s1"},
    {"type": "result", "session_id": "s1", "usage": {"input_tokens": 6, "output_tokens": 90, "cache_creation_input_tokens": 300, "cache_read_input_tokens": 3000},
     "modelUsage": {"claude-x": {"outputTokens": 500}}}]


def claude(session=SESSION, stream=STREAM):
    with saved(stream=stream, projects__here__s1=session) as d:
        return steps.record(d / "stream.jsonl", projects=d / "projects")


def test_claude_steps_have_the_last_counts_and_only_the_models_seconds():
    r = claude()
    assert [s["output_tokens"] for s in r["steps"]] == [50, 30, 10]       # not the stream's 1
    assert [s["seconds"] for s in r["steps"]] == [4.0, 2.0, 2.0]          # no tool time, no summary time
    assert [s["tools"] for s in r["steps"]] == [["look", "turn"], ["look"], []]
    first = r["steps"][0]
    assert (first["thinking_tokens"], first["new_input_tokens"], first["cache_write_tokens"], first["cache_read_tokens"]) == (20, 2, 100, 1000)
    assert (first["started"], first["ended"]) == ("2026-01-01T00:00:00.000Z", "2026-01-01T00:00:04.000Z")
    assert r["adds_up"] is True and r["problems"] == []


def test_summaries_and_the_debrief_are_kept_apart():
    r = claude()
    assert r["summaries"] == [{"after_step": 2, "ended": "2026-01-01T00:00:33.000Z", "seconds": 20.0, "tokens_before": 90000, "tokens_after": 9000}]
    assert [(s["output_tokens"], s["seconds"]) for s in r["after"]] == [(70, 5.0)]


def test_a_summary_made_during_the_debrief_is_not_the_runs():
    late = {"type": "system", "subtype": "compact_boundary", "uuid": "cut2", "timestamp": at(42), "compactMetadata": {"durationMs": 1000}}
    r = claude(SESSION[:-1] + [late] + SESSION[-1:])
    assert [s["after_step"] for s in r["summaries"]] == [2] and [s["seconds"] for s in r["after"]] == [3.0]


def test_a_run_continued_in_a_new_session_counts_nothing_twice():
    more = STREAM + [{"type": "assistant", "session_id": "s2", "message": {"id": "m9", "model": "claude-x", "content": []}},
                     {"type": "result", "session_id": "s2", "usage": use(25)}]
    with saved(stream=more, projects__here__s1=SESSION, projects__here__s2=SESSION[:-2] + [given(50, "go on"), said(52, "m9", use(25))]) as d:
        r = steps.record(d / "stream.jsonl", projects=d / "projects")
    assert [s["output_tokens"] for s in r["steps"]] == [50, 30, 10, 25] and r["adds_up"] is True
    assert [s["after_step"] for s in r["summaries"]] == [2] and r["steps"][3]["seconds"] == 2.0


def test_a_claude_stream_with_partial_messages_is_not_taken_for_agys():
    r = claude(stream=[{"type": "stream_event", "session_id": "s1", "event": {"type": "message_start"}}] + STREAM)
    assert r["source"] == "claude" and r["adds_up"] is True


def test_what_is_missing_stays_empty_and_is_said():
    cut = claude(SESSION[:-3] + [said(35, "m3", use(1), stop=None)])
    assert cut["steps"][2]["output_tokens"] is None and cut["steps"][2]["seconds"] is None
    assert cut["adds_up"] is False and "cut off" in cut["problems"][0]
    stopped = claude(stream=STREAM[:-1])
    assert len(stopped["steps"]) == 3 and stopped["adds_up"] is None and "no total" in stopped["problems"][0]
    with saved(stream=STREAM) as d:
        gone = steps.record(d / "stream.jsonl", projects=d / "projects")
    assert gone["steps"] == [] and gone["adds_up"] is False and "is gone" in gone["problems"][0]
    with saved(stream=[{"type": "assistant", "message": {"id": "local-1", "content": []}}]) as d:
        assert "no Claude Code session" in steps.record(d / "stream.jsonl", projects=d)["problems"][0]


def reply(step, out, thinking, seconds):
    return {"event": "step_update", "step_update": {"step_index": step, "state": "DONE", "step_type": "agent_response", "duration_seconds": seconds,
            "usage": {"input_tokens": 900, "output_tokens": out, "thinking_tokens": thinking, "cache_read_tokens": 100}}}


def call(step, state):
    return {"event": "step_update", "step_update": {"step_index": step, "state": state, "step_type": "tool", "tool_info": {"name": "mcp_house_wait", "parameters": {}}}}


def agy(total_output):
    return [{"event": "init", "conversation_id": "c1", "init": {"model": "gemini-x"}}, reply(1, 128, 101, 1.93), call(2, "ACTIVE"), call(2, "DONE"), reply(3, 40, 0, 0.5),
            {"event": "result", "result": {"usage": {"input_tokens": 1800, "output_tokens": total_output, "thinking_tokens": 101, "cache_read_tokens": 200}}}]


def test_agy_steps_count_the_thinking_once():
    log = [{"type": "PLANNER_RESPONSE", "step_index": i, "created_at": f"2026-01-01T00:00:0{i}Z"} for i in (1, 3, 5)]   # 5: the debrief
    with saved(stream=agy(168), log=log) as d:
        r = steps.record(d / "stream.jsonl", agy_log=d / "log.jsonl", server="house")
        bare = steps.record(d / "stream.jsonl")
    assert [(s["output_tokens"], s["thinking_tokens"], s["seconds"]) for s in r["steps"]] == [(128, 101, 1.93), (40, 0, 0.5)]
    assert [s["tools"] for s in r["steps"]] == [["mcp__house__wait"], []] and r["adds_up"] is True and r["after"] is None
    assert (r["steps"][0]["started"], r["steps"][0]["ended"]) == ("2026-01-01T00:00:01.000Z", "2026-01-01T00:00:02.930Z")
    assert bare["steps"][0]["started"] is None and bare["steps"][0]["seconds"] == 1.93


def test_a_wrong_sum_is_said_and_the_record_can_be_saved():
    with saved(stream=agy(269)) as d:
        r = steps.record(d / "stream.jsonl")
        assert r["adds_up"] is False and r["problems"] == ["output_tokens: the steps come to 168, the run's own total is 269"]
        assert json.loads(steps.save(r, d / "steps.json").read_text(encoding="utf-8")) == r
