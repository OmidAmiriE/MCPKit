"""Test agents get only their own prompt, tools and inputs, unless something is allowed by name."""
import json
import sys
import tempfile
from pathlib import Path

from mcpkit import claude_code as cc
from mcpkit import isolation as iso


def row(kind, **fields):
    return {"type": "attachment", "attachment": {"type": kind, **fields}}


def init(**fields):
    return {"type": "system", "subtype": "init", "session_id": "s1", "tools": ["mcp__house__look"],
            "mcp_servers": [{"name": "house", "status": "connected"}], "plugins": [{"name": "cc-plugin-verbs"}], "skills": [],
            "slash_commands": [], **fields}


def use(name, error=False, text="ok"):
    return [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": name, "input": {}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": text, "is_error": error}]}}]


CLEAN = [row("session_context", context={"userEmail": "The user's email address is a@b.c"}), row("prompt_snapshot", systemPrompt=["You tidy\n rooms."]),
         row("mcp_instructions_delta", addedNames=["house"]), row("total_tokens_reminder", text="x"), *use("mcp__house__look")]
LEAKS = {
    "git": row("session_context", context={"gitStatus": "Recent commits: 319ae64 a scorer"}),
    "notes": row("instructions", files=[{"path": "C:/Projects/CLAUDE.md"}]),
    "commands": row("skill_listing", names=["dataviz"], skillCount=1),
    "connectors": row("deferred_tools_delta", addedNames=["mcp__claude_ai_Gmail__reply"]),
    "subagents": row("agent_listing_delta", addedTypes=["Explore"]),
    "hooks": row("hook_additional_context", hookName="SessionStart", content="notes"),
    "files": row("compact_file_reference", filename="C:/Projects/notes.md"),
}


def saved(rows, **kw):
    f = Path(tempfile.mkdtemp()) / "s.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    return iso.check_saved(f, servers=["house"], **kw)


def raises(kind, fn, *a, **k):
    try:
        fn(*a, **k)
    except kind as e:
        return str(e)
    raise AssertionError(f"{kind.__name__} was not raised")


def test_clean_session():
    g = saved(CLEAN, system_prompt="You tidy rooms.")
    assert g.leaks == [] and g.report()["isolated"] and "email" in g.notes[0]


def test_every_leak_is_found_and_can_be_allowed():
    for extra, r in LEAKS.items():
        g = saved(CLEAN + [r])
        assert len(g.leaks) == 1 and g.leaks[0].startswith(iso.EXTRAS[extra]), (extra, g.leaks)
        g = saved(CLEAN + [r], allow=extra)
        assert g.leaks == [] and len(g.chosen) == 1 and not g.report()["isolated"], extra   # a choice, and the record shows it


def test_changed_system_prompt():
    """Seen 2026-12-24: a resumed session got Claude Code's standard prompt after its summary."""
    other = row("prompt_snapshot", systemPrompt=["You are an agent working with the user", "# Memory"])
    assert "another system prompt" in saved(CLEAN + [other]).leaks[0]
    assert saved([other, other]).leaks == []   # a baseline that is meant to have the standard prompt
    assert saved([other], system_prompt="You tidy rooms.").leaks


def test_resumed_session_keeps_its_first_instructions():
    """Seen 2026-12-24: the instructions got a new line, but the resumed session went on with the old ones."""
    old, standard = CLEAN[1], row("prompt_snapshot", systemPrompt=["You are an agent working with the user"])
    g = saved([old, old], system_prompt="You tidy rooms. New line.", resumed=True)
    assert g.leaks == [] and "started with" in g.notes[0]
    assert saved([old, old], system_prompt="You tidy rooms. New line.").leaks          # not resumed: it should have had them
    assert saved([old, standard], system_prompt="You tidy rooms.", resumed=True).leaks   # Claude Code's own is still caught


def test_tools():
    assert "Read" in saved(use("Read")).leaks[0]
    assert saved(use("Read"), builtin_tools="Bash,Read").leaks == []
    g = saved(use("look", error=True))   # a mistyped name, or a tool it was refused
    assert g.leaks == [] and "look" in g.notes[0]
    assert saved(use("StructuredOutput")).leaks == []


def test_project_paths_are_counted():
    g = saved(use("mcp__house__look", text="saved C:\\Projects\\runs\\a.png and c:/projects/runs/b.png"), hide=["C:/Projects"])
    assert g.leaks == [] and g.report()["project_paths_in_results"] == 2


def test_stream_start():
    def start(**f):
        g = iso.Guard(servers=["house"], stop=False)
        g.event(init(**f))
        return g.leaks
    assert start() == []
    assert "connectors" in start(mcp_servers=[{"name": "house"}, {"name": "claude.ai Gmail"}])[0]
    assert "2 switched on" in start(skills=["a"], slash_commands=["a", "b"])[0]
    assert "plugins mine" in start(plugins=[{"name": "mine"}])[0]
    assert "memory" in start(memory_paths={"auto": "C:/x/memory"})[0]
    assert "Bash" in start(tools=["Bash", "mcp__house__look"])[0]
    assert "not in" in folder_leak()


def folder_leak():
    d = tempfile.mkdtemp()
    g = iso.Guard(servers=["house"], folder=d, stop=False)
    g.event(init(cwd=str(Path(d).parent)))
    return g.leaks[0]


def test_unknown_name_is_an_error():
    msg = raises(ValueError, iso.allowed, ("gti",))
    assert "gti" in msg and "git" in msg.split("allow:")[1]
    assert not iso.Guard(allow="git").report()["isolated"]   # allowed but not given still counts as a choice
    assert iso.allowed("git, memory") == {"git", "memory"} and iso.allowed(None) == set()


def test_launch_is_isolated_by_default():
    cmd = cc.command("claude", "Go.")
    assert cmd[cmd.index("--setting-sources") + 1] == "" and cmd[cmd.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in cmd and "--disable-slash-commands" in cmd
    base = {"PATH": "p", "CLAUDE_CODE_USER_EMAIL": "a@b.c", "CLAUDECODE": "1", "AI_AGENT": "x", "MCP_CONNECTION_NONBLOCKING": "1",
            "CLAUDE_CONFIG_DIR": "c", "HOUSE_ROOM": "attic"}
    env = cc.environment(base)
    assert env == {"PATH": "p", "CLAUDE_CONFIG_DIR": "c", "HOUSE_ROOM": "attic",
                   "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1", cc.HIDE_DETAILS: "1", **cc.NO_ADVISOR}


def test_extras_by_name():
    cmd = cc.command("claude", "Go.", allow=("settings", "connectors", "commands"))
    assert not {"--setting-sources", "--strict-mcp-config", "--disable-slash-commands"} & set(cmd)
    env = cc.environment({"CLAUDE_CODE_USER_EMAIL": "a@b.c", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}, allow=("session", "memory", "git"), system_details=True)
    assert env == {"CLAUDE_CODE_USER_EMAIL": "a@b.c", **cc.NO_ADVISOR}
    raises(ValueError, cc.command, "claude", allow="everything")


def test_window_command():
    cmd = cc.command("claude", "Go.", window=True, session_id="u1")
    assert cmd[:2] == ["claude", "Go."] and not {"-p", "--output-format", "--verbose"} & set(cmd)
    assert cmd[cmd.index("--session-id") + 1] == "u1"


def test_workplace():
    root = Path(tempfile.mkdtemp()) / "work"
    d = iso.workplace("a1", root)
    assert d.is_dir() and d == iso.workplace("a1", root)
    (d / "notes.txt").write_text("x")
    assert "notes.txt" in raises(iso.NotIsolated, iso.workplace, "a1", root)
    assert iso.workplace("a1", root, own=("notes.txt",)) == d
    (root / "CLAUDE.md").write_text("x")
    assert "CLAUDE.md" in raises(iso.NotIsolated, iso.workplace, "a2", root)
    assert iso.workplace("a2", root, allow="notes").is_dir()
    (root / "CLAUDE.md").unlink()
    one, two = iso.workplace(None, root), iso.workplace(None, root)
    assert one != two and one.is_dir() and one.name.startswith("w")


# ----- a whole run, with a small script in place of Claude Code -----
FAKE = '''
import json, sys, time
f, rows, stream = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
with open(f, "w", encoding="utf-8") as out:
    for r in rows: out.write(json.dumps(r) + "\\n")
for ev in stream:
    print(json.dumps(ev), flush=True); time.sleep(0.05)
time.sleep(float(sys.argv[4]))
print(json.dumps({"type": "result", "result": "done", "session_id": "s1"}), flush=True)
'''


def launch(rows, wait=0.0, starter=None, **guard):
    top = Path(tempfile.mkdtemp())
    folder, projects = top / "a1", top / "projects"
    folder.mkdir()
    f = cc.project_dir(folder, projects) / "s1.jsonl"
    f.parent.mkdir(parents=True)
    g = iso.Guard(servers=["house"], folder=folder, projects=projects, **guard)
    cmd = [sys.executable, "-c", FAKE, str(f), json.dumps(rows), json.dumps([init(cwd=str(folder))]), str(wait)]
    return g, starter(cmd, g, cwd=folder) if starter else cc.run(cmd, guard=g, cwd=folder)


def test_run_passes_a_clean_agent():
    g, done = launch(CLEAN)
    assert done.stream.result["result"] == "done" and g.report()["session_file_checked"] and g.report()["isolated"]


def test_run_stops_at_a_leak():
    import time
    t = time.time()
    msg = raises(iso.Leak, launch, CLEAN + [LEAKS["git"]], wait=30)
    assert "git status" in msg and time.time() - t < 15   # killed, not waited for


def test_run_stops_at_a_leak_while_nothing_is_printed():
    """The leak is written after the last event, and the agent goes on for half a minute without a word."""
    import time
    fake, late = FAKE, 'time.sleep(1.5); open(f, "a").write(json.dumps(%r) + "\\n")\ntime.sleep(float(sys.argv[4]))' % (LEAKS["notes"],)
    globals()["FAKE"] = fake.replace("time.sleep(float(sys.argv[4]))", late)
    t = time.time()
    try:
        assert "CLAUDE.md" in raises(iso.Leak, launch, CLEAN, wait=30)
    finally:
        globals()["FAKE"] = fake
    assert time.time() - t < 15


def test_leak_after_the_last_event():
    """A leak written while nothing more is printed is still found at the end."""
    top = Path(tempfile.mkdtemp())
    f = cc.project_dir(top, top / "p") / "s1.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(CLEAN[0]) + "\n")
    g = iso.Guard(servers=["house"], folder=top, projects=top / "p")
    g.event(init(cwd=str(top)))
    with open(f, "a") as out:
        out.write(json.dumps(LEAKS["notes"]))   # no line end: still being written
    g.look()
    raises(iso.Leak, g.finish)


def test_window_run_stops_at_a_leak():
    def window(cmd, g, cwd):
        g.session_id = "s1"
        return cc.run_window(cmd, g, cwd=cwd, every=0.1)
    raises(iso.Leak, launch, CLEAN + [LEAKS["connectors"]], wait=30, starter=window)
    assert launch(CLEAN, starter=window)[1] == 0


def test_missing_session_file_is_said():
    g = iso.Guard(servers=["house"], folder=tempfile.mkdtemp(), projects=tempfile.mkdtemp())
    g.event(init())
    g.finish()
    assert "only the stream" in g.notes[0] and not g.report()["session_file_checked"]


# ----- the requests themselves -----
def sent(added="Today's date is 2026-12-26.", prompt="You tidy\n rooms.", tools=("mcp__house__look",), said="Go."):
    """A request as Claude Code 2.1.357 sends it."""
    return {"system": [{"type": "text", "text": t} for t in ("x-anthropic-billing-header: cc_version=2;", "You are a Claude agent, built on Anthropic's Claude Agent SDK.", prompt)],
            "tools": [{"name": n} for n in (*tools, "DeferredToolPlaceholder")],
            "messages": [{"role": "user", "content": said}, {"role": "system", "content": [{"type": "text", "text": added}]},
                         {"role": "user", "content": [{"type": "tool_result", "content": "Contents of C:/Projects/CLAUDE.md"}]}]}


def of_request(body, **kw):
    g = iso.Guard(**{"servers": ["house"], "system_prompt": "You tidy rooms.", "stop": False, **kw})
    g.request(body)
    return g


def test_a_clean_request():
    g = of_request(sent())
    assert g.leaks == [] and g.notes == [] and g.report()["requests_checked"] == 1, (g.leaks, g.notes)
    assert of_request(sent(said="What does '# gitStatus' mean?")).leaks == []   # the test's own words are not searched


def test_leaks_in_a_request():
    texts = {"git": "# gitStatus\nThis is the git status at the start", "notes": "Contents of C:\\Projects\\CLAUDE.md (project instructions):",
             "commands": "The following skills are available for use with the Skill tool:", "hooks": "SessionStart hook additional context: x",
             "connectors": "The following deferred tools are available:\nmcp__claude_ai_Gmail__reply", "subagents": "Available agent types for the Agent tool:"}
    for extra, text in texts.items():
        for body in (sent(text), sent(said=f"<system-reminder>\n{text}\n</system-reminder>\nGo.")):   # both places it uses
            g = of_request(body)
            assert len(g.leaks) == 1 and g.leaks[0].startswith(iso.EXTRAS[extra]), (extra, g.leaks)
            assert of_request(body, allow=extra).leaks == []
    assert "Read" in of_request(sent(tools=("Read",))).leaks[0]
    assert "advisor" in of_request(sent(tools=("mcp__house__look", "advisor"))).leaks[0]   # found by the first live start, 2026-12-26
    assert "another system prompt" in of_request(sent(prompt="You are an agent working with the user")).leaks[0]
    assert of_request(sent(prompt="Anything"), system_prompt=None).leaks == []   # a baseline has Claude Code's own


def test_a_request_that_continues():
    """Signed in, the second request has no prompt of its own (2026-12-26: a false alarm stopped a clean start)."""
    g = of_request(sent())
    g.request({**sent(prompt=""), "tools": []})
    assert g.leaks == [] and g.sent == 2
    g.request(sent(prompt="You are an agent working with the user"))
    assert "another system prompt" in g.leaks[0]
    assert of_request(sent(prompt="")).leaks   # the first one must have ours


def test_request_records_in_the_session_file():
    shape = lambda **kw: {"type": "api-request-shape", "shape": {k: sent(**kw)[k] for k in ("system", "tools")}}
    assert saved(CLEAN + [shape()], system_prompt="You tidy rooms.").leaks == []
    assert "advisor" in saved(CLEAN + [shape(tools=("advisor",))], system_prompt="You tidy rooms.").leaks[0]


def test_an_email_address_in_other_words_is_noted_too():
    g = of_request(sent("Signed in as jo@example.com."))
    assert g.leaks == [] and len(g.notes) == 1 and "email" in g.notes[0] and "example" not in g.notes[0], g.notes


def test_folder_and_email_in_a_request_are_noted():
    g = of_request(sent("# Environment\n - Primary working directory: C:\\work\\a1\nThe user's email address is a@b.c."))
    assert g.leaks == [] and len(g.notes) == 2 and "email" in g.notes[0] and "folder" in g.notes[1]
    g = of_request(sent("- Primary working directory: C:\\work\\w1", tools=("Read",)), builtin_tools="Read")   # it needs its folder
    assert g.leaks == [] and g.notes == []
    on, off = cc.environment({}, system_details=True), cc.environment({})
    assert cc.HIDE_DETAILS not in on and off[cc.HIDE_DETAILS] == "1"


SAVES = '''
import json, os, sys, time
d = os.environ["OTEL_LOG_RAW_API_BODIES"][len("file:"):]
open(os.path.join(d, "a.request.json"), "w").write(sys.argv[1]); open(os.path.join(d, "b.response.json"), "w").write("{}")
half = open(os.path.join(d, "c.request.json"), "w"); half.write('{"system": '); half.flush()
print(json.dumps({"type": "system", "subtype": "init", "session_id": "s1", "where": d, "sends": os.environ["OTEL_LOGS_EXPORTER"]}), flush=True)
time.sleep(float(sys.argv[2]))
print(json.dumps({"type": "result", "result": "done"}), flush=True)
'''


def test_run_reads_the_requests_and_deletes_them():
    g = iso.Guard(servers=["house"], system_prompt="You tidy rooms.")
    done = cc.run([sys.executable, "-c", SAVES, json.dumps(sent()), "0"], guard=g)
    assert g.sent == 1 and g.leaks == [] and done.stream.init["sends"] == "none"
    assert not Path(done.stream.init["where"]).exists()   # with the half-written one


def test_run_stops_at_a_leak_in_a_request():
    import time
    t, where = time.time(), []
    msg = raises(iso.Leak, cc.run, [sys.executable, "-c", SAVES, json.dumps(sent("# gitStatus\nx")), "30"],
                 guard=iso.Guard(servers=["house"]), on_event=lambda ev: where.append(ev.get("where")))
    assert "git status" in msg and time.time() - t < 15 and not Path(where[0]).exists()
