"""codex: the launcher, the events, the steps and the guard, from made-up logs. The real program is in test_real_codex.py."""
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from mcpkit import claude_code as cc
from mcpkit import codex, events, isolation, steps

SID = "0197-made-up"
PROMPT = "You are a tester."


@contextmanager
def own_home():
    was = os.environ.get("MCPKIT_SIGNIN")
    with tempfile.TemporaryDirectory() as d:
        os.environ["MCPKIT_SIGNIN"] = d
        try:
            yield Path(d).resolve()
        finally:
            os.environ.pop("MCPKIT_SIGNIN") if was is None else os.environ.update(MCPKIT_SIGNIN=was)


@contextmanager
def no_catalog():
    was, codex.catalog = codex.catalog, lambda cli, model: Path("models.json")
    try:
        yield
    finally:
        codex.catalog = was


def test_the_command_switches_everything_of_codex_off():
    with tempfile.TemporaryDirectory() as d, no_catalog():
        sp = Path(d) / "sp.md"
        sp.write_text(PROMPT, encoding="utf-8")
        entry = cc.server_entry(r"C:\py thon.exe", ['say "hi"', "é"], {"ROOM": "x=1"})
        cmd = codex.command("codex", model="m", instructions_file=sp, servers={"house": entry}, effort="low", compact_tokens=85000)
        assert cmd[-1] == "-" and "--ignore-user-config" in cmd and "--no-subagents" in cmd and "resume" not in cmd
        off = {cmd[i + 1] for i, x in enumerate(cmd) if x == "--disable"}
        assert {"shell_tool", "hooks", "apps", "plugins", "memories", "multi_agent"} <= off
        given = dict(cmd[i + 1].split("=", 1) for i, x in enumerate(cmd) if x == "-c")
        assert given["project_doc_max_bytes"] == "0" and given["approval_policy"] == '"never"' and given["model_auto_compact_token_limit"] == "85000"
        try:
            import tomllib
            server = tomllib.loads("s=" + given["mcp_servers.house"])["s"]
            assert (server["command"], server["args"], server["env"]) == (entry["command"], entry["args"], entry["env"]) and server["required"] is True
        except ImportError:   # Python 3.10
            pass
        more = codex.command("codex", model="m", instructions_file=sp, allow=("hooks", "subagents", "settings"), resume=SID)
        assert more[-3:] == ["resume", SID, "-"] and "hooks" not in more and "--no-subagents" not in more and "--ignore-user-config" not in more
        sp.write_text(" \n", encoding="utf-8")
        try:
            codex.command("codex", model="m", instructions_file=sp)
            assert False, "empty instructions must be refused: Codex would use its own"
        except ValueError:
            pass


def test_the_environment_has_its_own_folder_and_no_keys():
    with own_home() as d:
        env = codex.environment({"OPENAI_API_KEY": "x", "CODEX_HOME": "yours", "CLAUDE_CODE_X": "1", "PATH": "p"}, MORE=1)
        assert env == {"PATH": "p", "CODEX_HOME": str(d / "codex"), "MORE": "1"}
        assert codex.environment({}, allow="settings")["CODEX_HOME"] == str(Path.home() / ".codex")
        (d / "codex" / "AGENTS.md").write_text("a note", encoding="utf-8")
        try:
            codex.environment({})
            assert False, "Codex reads this file whatever the settings say"
        except isolation.NotIsolated:
            pass


def item(kind, state="completed", n=0, **more):
    return {"type": f"item.{state}", "item": {"id": f"item_{n}", "type": kind, **more}}


def test_codex_events_become_the_common_format():
    call = {"server": "house", "tool": "wait", "arguments": {"seconds": 5}}
    stream = [{"type": "thread.started", "thread_id": SID}, {"type": "turn.started"}, {"type": "error", "message": "Reconnecting... 1/5"},
              item("reasoning", n=0, text="Hm."),
              item("mcp_tool_call", "started", 1, **call), item("mcp_tool_call", n=1, **call, status="completed", result={"content": [{"type": "text", "text": "NOW"}, {"type": "image"}]}),
              item("mcp_tool_call", n=2, **call, status="failed", error={"message": "no"}),   # without a start
              item("tool_call", n=3, tool="shell"), item("command_execution", n=4, command="dir", aggregated_output="x", status="completed"),
              item("agent_message", n=5, text="Finished."),
              {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 700, "cache_write_input_tokens": 100, "output_tokens": 50, "reasoning_output_tokens": 20}}]
    turn = events.FromCodex(["house"], "m")
    out = [e for ev in stream for e in turn.feed(ev)]
    s = cc.Stream()
    for e in out:
        s._take(e)
    assert s.session_id == SID and s.model == "m" and s.server_status("house") == "connected" and s.texts == ["Finished."]
    assert [c["name"] for c in s.tool_calls()] == ["mcp__house__wait", "mcp__house__wait", "shell", "command_execution"]
    results = [b for e in out if e["type"] == "user" for b in e["message"]["content"]]
    assert [(r["content"], r["is_error"]) for r in results] == [("NOW\n(image)", False), ("no", True), ("x", False)]
    got = events.summary(out, "house")
    assert got["error"] is None and got["result"] == "Finished." and got["tokens"] == {"read": 1000, "cached": 700, "written": 50}
    failed = events.summary(turn.feed({"type": "turn.failed", "error": {"message": "usage limit"}}))
    assert failed["error"] == "usage limit"


def row(second, kind, **payload):
    return {"timestamp": f"2026-01-01T00:00:{second:06.3f}Z", "type": kind, "payload": payload}


def says(second, role, text):
    return row(second, "response_item", type="message", role=role, content=[{"type": "input_text", "text": text}])


def count(second, turn, read, cached, wrote):
    """The line Codex writes after each reply."""
    return row(second, "token_usage_record", turn_id=turn, model="m", usage={
        "input_tokens": read, "cached_input_tokens": cached, "output_tokens": wrote, "reasoning_output_tokens": 5})


def rollout():
    call = {"type": "function_call", "name": "wait", "namespace": "mcp__house"}
    return [row(0, "session_meta", base_instructions={"text": PROMPT}, cwd=str(Path.home())),
            row(0, "response_item", type="additional_tools", role="developer", tools=[
                {"type": "namespace", "name": "functions", "tools": [{"name": "read_mcp_resource"}]}, {"type": "namespace", "name": "mcp__house", "tools": [{"name": "wait"}]}]),
            says(0, "developer", PROMPT), says(1, "user", "Go."),
            row(3, "response_item", **call), count(3, "t1", 1000, 0, 50), row(13, "response_item", type="function_call_output", output="ok"),
            count(18, "t1", 1100, 900, 40), row(18.5, "compacted", replacement_history=[says(0, "developer", PROMPT)["payload"]]),
            says(20, "assistant", "Finished."), count(20, "t1", 300, 200, 30),
            says(30, "user", "Debrief, please."), says(34, "assistant", "It went well."), count(34, "t2", 500, 400, 70)]


def saved(rows, home):
    f = home / "sessions" / "2026" / "01" / "01" / f"rollout-2026-01-01T00-00-00-{SID}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return f


def record(home, usage=None, rows=None):
    saved(rollout() if rows is None else rows, home)
    stream = home / "stream.jsonl"
    end = [{"type": "turn.completed", "usage": dict(zip(("input_tokens", "cached_input_tokens", "output_tokens"), usage))}] if usage else []
    stream.write_text("".join(json.dumps(r) + "\n" for r in [{"type": "thread.started", "thread_id": SID}, *end]), encoding="utf-8")
    return steps.record(stream, projects=home)


def test_steps_of_a_run_its_summary_and_its_debrief():
    with tempfile.TemporaryDirectory() as d:
        r = record(Path(d), (1300, 200, 80))   # Codex's total leaves the summary out
        assert [(s["step"], s["seconds"], s["output_tokens"], s["new_input_tokens"], s["cache_read_tokens"], s["tools"]) for s in r["steps"]] == [
            (1, 2.0, 50, 1000, 0, ["mcp__house__wait"]), (2, 1.5, 30, 100, 200, [])], r["steps"]
        assert [(s["after_step"], s["seconds"], s["output_tokens"]) for s in r["summaries"]] == [(1, 5.0, 40)]
        assert [(s["seconds"], s["output_tokens"]) for s in r["after"]] == [(4.0, 70)] and r["adds_up"] is True and r["problems"] == []
        debrief = record(Path(d), (1800, 600, 150))   # the debrief's own stream: Codex gives the total of both
        assert [s["output_tokens"] for s in debrief["steps"]] == [70] and debrief["total"]["output_tokens"] == 70 and debrief["adds_up"] is True


def test_steps_say_what_is_missing():
    with tempfile.TemporaryDirectory() as d:
        stopped = record(Path(d))
        assert len(stopped["steps"]) == 2 and stopped["adds_up"] is None and len(stopped["problems"]) == 2
        assert record(Path(d), (9, 9, 9))["adds_up"] is False
        assert record(Path(d), rows=[])["steps"] == []
        thought = record(Path(d), rows=[says(1, "user", "Go."), row(2, "response_item", type="reasoning"), count(2, "t1", 10, 0, 5)])
        assert len(thought["steps"]) == 1 and thought["summaries"] == [], "a reply of thinking only is still a step"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "s.jsonl").write_text(json.dumps({"type": "thread.started", "thread_id": SID}), encoding="utf-8")
        assert "is gone" in steps.record(Path(d) / "s.jsonl", projects=d)["problems"][0]


def checked(rows, **kw):
    with tempfile.TemporaryDirectory() as d:
        return isolation.check_saved(saved(rows, Path(d)), servers=["house"], system_prompt=PROMPT, **kw)


def test_the_guard_reads_codexs_record():
    good = checked(rollout())
    assert good.leaks == [] and good.report()["isolated"] and good.tools == 2, good.report()
    tool = lambda space, name: row(0, "response_item", type="additional_tools", tools=[{"type": "namespace", "name": space, "tools": [{"name": name}]}])
    for bad, kind in ((says(1, "user", "# AGENTS.md instructions for C:\\x"), "notes"), (says(1, "developer", "<skills_instructions>\n## Skills"), "commands"),
                      (tool("mcp__other", "x"), "connectors"), (says(1, "developer", "<multi_agent_mode>"), "subagents")):
        found = checked(rollout() + [bad])
        assert any(x.startswith(isolation.EXTRAS[kind]) for x in found.leaks) and not found.report()["isolated"], (kind, found.leaks)
    told = checked(rollout() + [says(1, "user", "Signed in as jo@example.com.")])
    assert told.leaks == [] and any("email" in n for n in told.notes) and "example" not in str(told.report()), told.report()
    assert not any("email" in n for n in good.notes)
    results = checked(rollout() + [row(2, "response_item", type="function_call_output", output="jo@example.com")])
    assert not any("email" in n for n in results.notes), "what a tool says is not Codex's doing"
    assert "a built-in tool" in checked(rollout() + [tool("functions", "exec")]).leaks[0]
    assert "another system prompt" in checked(rollout() + [says(1, "developer", "You are Codex.")]).leaks[0]
    assert "another system prompt" in checked([row(0, "session_meta", base_instructions={"text": "You are Codex."})]).leaks[0]
    unknown = checked([r for r in rollout() if r["payload"].get("type") != "additional_tools"])
    assert not unknown.report()["isolated"] and any("not checked" in n for n in unknown.notes), "a record without the tools proves nothing"
