"""The Claude Code launcher helpers: argv, env, stream reading, costs, sessions."""
import json
import tempfile
from pathlib import Path

from mcpkit import claude_code as cc

STREAM = [
    {"type": "system", "subtype": "init", "session_id": "s1", "model": "claude-haiku-5-5",
     "mcp_servers": [{"name": "house", "status": "connected"}]},
    {"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": "Looking."},
        {"type": "tool_use", "id": "t1", "name": "mcp__house__render", "input": {"view": "front"}}],
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 50, "output_tokens": 5}}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}},
    {"type": "system", "subtype": "compact_boundary", "compact_metadata": {"trigger": "auto", "pre_tokens": 80000}},
    {"type": "assistant", "message": {"id": "m2", "content": [
        {"type": "tool_use", "id": "t2", "name": "mcp__house__plan", "input": {"add": ["a"]}},
        {"type": "tool_use", "id": "t3", "name": "Read", "input": {"file_path": "x"}}],
        "usage": {"input_tokens": 20, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 0, "output_tokens": 9}}},
    {"type": "result", "subtype": "success", "is_error": False, "result": "done", "session_id": "s1", "total_cost_usd": 0.05,
     "num_turns": 2},
]
TEXT = "\n".join(json.dumps(e) for e in STREAM) + "\nnot json\n"


def test_compact():
    assert cc.compact_window(85000) == (105000, 100)
    assert cc.compact_window(60000) == (100000, 75)
    assert cc.compact_env(100000) == {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "120000", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "100"}
    assert cc.compact_env(0) == {} and cc.compact_env(None) == {}


def test_environment():
    env = cc.environment({"A": "1"}, compact_tokens=85000, mcp_timeout_ms=120000, tool_timeout_ms=900000, X=2)
    assert env == {"A": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1", cc.HIDE_DETAILS: "1", **cc.NO_ADVISOR, "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "105000",
                   "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "100", "MCP_TIMEOUT": "120000", "MCP_TOOL_TIMEOUT": "900000", "X": "2"}


def test_command_with_a_budget_and_a_fork():
    """The same argv as one built by hand."""
    old = ["claude", "-p", "--model", "haiku", "--effort", "medium", "--input-format", "stream-json", "--output-format", "stream-json",
           "--verbose", "--system-prompt-file", "sp.txt", "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--mcp-config", "m.json",
           "--allowedTools", "mcp__house", "--disable-slash-commands", "--max-budget-usd", "0.50", "--resume", "abc", "--fork-session"]
    new = cc.command("claude", model="haiku", effort="medium", stream_input=True, system_prompt_file="sp.txt", mcp_config="m.json",
                     allow_servers=["house"], max_budget_usd=0.5, resume="abc", fork=True)
    assert new == old


def test_command_with_settings_and_skills():
    """Settings and skills are off unless they are asked for."""
    old = ["claude", "-p", "Go.", "--system-prompt", "You are the tester.", "--mcp-config", ".mcp.json", "--strict-mcp-config",
           "--tools", "", "--allowedTools", "mcp__house__*", "--output-format", "stream-json", "--verbose", "--model", "sonnet"]
    new = cc.command("claude", "Go.", system_prompt="You are the tester.", mcp_config=".mcp.json", allowed_tools=["mcp__house__*"],
                     allow=("settings", "commands"), extra=["--model", "sonnet"])
    assert sorted(new) == sorted(old) and new[:3] == old[:3]


def test_stream():
    s = cc.Stream()
    for line in TEXT.splitlines():
        s.feed(line)
    assert s.session_id == "s1" and s.model == "claude-haiku-5-5" and s.server_status("house") == "connected"
    assert s.server_status("other") == "missing"
    assert s.texts == ["Looking."] and s.result["result"] == "done" and not s.is_error
    assert s.tool_calls("house") == [{"id": "t1", "name": "render", "arguments": '{"view": "front"}'},
                                     {"id": "t2", "name": "plan", "arguments": '{"add": ["a"]}'}]
    assert len(s.tool_calls()) == 3
    assert s.last_context() == (2020, 2)   # the last step's context, not the sum the result reports
    assert s.compactions == [{"trigger": "auto", "pre_tokens": 80000}]
    assert cc.mcp_calls(TEXT, "house")[1]["name"] == "plan" and cc.last_context(TEXT) == (2020, 2)
    assert cc.result_event(TEXT)["total_cost_usd"] == 0.05 and cc.result_event("") == {}


def test_session_costs():
    c = cc.SessionCosts()
    assert c.call_usd({"session_id": "a", "total_cost_usd": 0.10}) == 0.10
    assert abs(c.call_usd({"session_id": "a", "total_cost_usd": 0.25}) - 0.15) < 1e-9   # resumed: only the new part
    assert c.call_usd({"session_id": "b", "total_cost_usd": 0.02}) == 0.02
    assert c.call_usd({"session_id": "a"}) is None


def test_user_message_and_config():
    line = json.loads(cc.user_message("hi"))
    assert line == {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}
    d = Path(tempfile.mkdtemp())
    cc.write_mcp_config(d / "m.json", {"house": cc.server_entry("python", ["s.py", d], {"K": "1"})})
    assert json.loads((d / "m.json").read_text()) == {"mcpServers": {"house": {"command": "python", "args": ["s.py", str(d)], "env": {"K": "1"}}}}


def test_session_here():
    projects = Path(tempfile.mkdtemp())
    (projects / "F--old-place").mkdir()
    (projects / "F--old-place" / "sid1.jsonl").write_text("{}", encoding="utf-8")
    cwd = Path(tempfile.mkdtemp())
    copy = cc.session_here("sid1", cwd, projects)
    assert copy.exists() and copy.parent == cc.project_dir(cwd, projects)
    assert (projects / "F--old-place" / "sid1.jsonl").exists()   # the original stays
    try:
        cc.session_here("nope", cwd, projects)
        assert False
    except FileNotFoundError:
        pass


def test_run_follows_the_stream_saves_it_and_keeps_stderr_apart():
    import sys, tempfile
    from pathlib import Path
    from mcpkit.claude_code import run
    child = ("import sys, json\n"
             "sys.stderr.write('noise ' * 20000)\n"   # more than a pipe holds: must not stall the run
             "first = sys.stdin.readline()\n"
             "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'm', 'session_id': 's1'}))\n"
             "print('not json')\n"
             "print(json.dumps({'type': 'assistant', 'message': {'id': 'a', 'content': [{'type': 'text', 'text': first.strip()}]}}))\n"
             "print(json.dumps({'type': 'result', 'is_error': False, 'result': 'ok', 'session_id': 's1'}))\n")
    seen = []
    with tempfile.TemporaryDirectory() as d:
        saved = Path(d) / "stream.jsonl"
        done = run([sys.executable, "-c", child], stdin="hello\n", save_to=saved, on_event=seen.append, timeout=60)
        assert done.returncode == 0 and not done.timed_out and done.stderr.startswith("noise")
        assert done.stream.texts == ["hello"] and done.stream.session_id == "s1" and done.stream.result["result"] == "ok"
        assert len(seen) == 3 and len(done.lines) == 4 and saved.read_text(encoding="utf-8").count("\n") == 4
        again = run([sys.executable, "-c", child], stdin="again\n", save_to=saved, append=True)
        assert saved.read_text(encoding="utf-8").count("\n") == 8 and again.stream.texts == ["again"]
    slow = run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)
    assert slow.timed_out and slow.seconds < 15


def test_a_failing_callback_does_not_leave_the_run_going():
    import subprocess, sys, time
    from mcpkit import claude_code as cc
    started, real = [], subprocess.Popen

    class Popen(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            started.append(self)
    subprocess.Popen = Popen
    try:
        cc.run([sys.executable, "-c", "import time; print(1, flush=True); time.sleep(30)"], on_line=lambda line: 1 / 0)
    except ZeroDivisionError:
        pass
    finally:
        subprocess.Popen = real
    assert started[0].wait(timeout=5) is not None


def test_a_long_input_and_a_full_output_do_not_wait_on_each_other():
    import sys
    from mcpkit import claude_code as cc
    code = "import sys; print('x' * 300000, flush=True); print(len(sys.stdin.read()))"
    done = cc.run([sys.executable, "-c", code], stdin="y" * 3000000, timeout=20)
    assert not done.timed_out and done.lines[-1].strip() == "3000000"


def test_a_small_budget_is_not_rounded_away():
    from mcpkit import claude_code as cc
    def budget(x):
        c = cc.command("claude", max_budget_usd=x)
        return c[c.index("--max-budget-usd") + 1]
    assert [budget(x) for x in (0.15, 1, 0.004, 0.125)] == ["0.15", "1.00", "0.004", "0.125"]
