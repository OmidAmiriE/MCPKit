"""agy: our own agent file, and the check of the prompt agy saves."""
import json
import sqlite3
import tempfile
from pathlib import Path

from mcpkit import agy
from mcpkit import isolation as iso
from mcpkit.events import from_agy

OURS = "You look after a house."


def field(n, value):
    """One protobuf field, as agy writes them."""
    def varint(v):
        out = b""
        while True:
            v, low = v >> 7, v & 127
            out += bytes([low | (128 if v else 0)])
            if not v:
                return out
    if isinstance(value, int):
        return varint(n << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(n << 3 | 2) + varint(len(value)) + value


def record(system=OURS, sections=(("body", OURS),), tools=("mcp_house_look",), messages=("<USER_REQUEST>\nGo.\n</USER_REQUEST>",)):
    b = field(1, system)
    b += b"".join(field(2, field(2, 1) + field(3, m)) for m in messages)
    b += b"".join(field(8, field(1, t) + field(2, "what it does")) for t in tools)
    b += b"".join(field(16, field(1, name) + field(2, text)) for name, text in sections)
    return field(3, 5) + field(1, b + field(21, "Gemini"))


def database(*records, home=None, session="s1"):
    f = agy.conversation(session, home or tempfile.mkdtemp())
    f.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f)
    db.execute("create table if not exists gen_metadata (idx integer primary key, data blob, size integer)")
    n = db.execute("select count(*) from gen_metadata").fetchone()[0]
    db.executemany("insert into gen_metadata values (?, ?, 0)", [(n + i, r) for i, r in enumerate(records)])
    db.commit()
    db.close()
    return f


def check(system_prompt=OURS, **kw):
    if "sections" in kw and "system" not in kw:
        kw["system"] = "\n".join(t for _, t in kw["sections"])
    return iso.check_saved(database(record(**kw)), servers=["house"], system_prompt=system_prompt, folder="C:/work/a2")


def test_reads_the_newest_prompt():
    spent = field(1, field(9, field(10, 5)))   # an earlier record: only token counts are left in it
    f = database(spent, record(tools=["mcp_house_look", "read_file"]))
    got = agy.given(f)
    assert got["system"] == OURS and got["tools"] == ["mcp_house_look", "read_file"] and got["sections"] == {"body": OURS}
    assert got["messages"][0]["role"] == 1 and "Go." in got["messages"][0]["text"]
    assert agy.given(f, got["record"]) is None   # nothing new
    assert agy.given(f.parent / "none.db") is None and agy.given(database(b"\xff\xff\x07")) is None and agy.given(database()) is None


def test_our_own_agent_is_clean():
    g = check()
    assert g.leaks == [] and g.notes == [] and g.report()["session_file_checked"] and g.report()["tools"] == 1
    assert check(sections=[("System Prompt", f"<System Prompt>\n{OURS}\n</System Prompt>")]).leaks == []   # as agy 1.6.4 writes it
    g = check(tools=["mcp_house_look", "list_resources", "read_resource", "manage_task"])
    assert g.leaks == [] and "manage_task" in g.notes[0] and g.report()["isolated"]
    assert check(sections=[("role", "# Role\n" + OURS), ("user_information", "Active Workspaces:\n- C:\\work\\a2\nOther: x"),
                           ("mcp_servers", "# <serverName>\n# house\nlook")]).leaks == []
    assert check(sections=[]).leaks != [] and check(sections=[], system=OURS).leaks == []


def test_what_agy_adds_is_found():
    for extra, name, text in (("skills", "skills", "- run-workflow (C:/x)"), ("skills", "slash_commands", "/goal"),
                              ("agents it can start", "subagents", "- research"), ("instruction files", "user_rules", "<RULE[C:/Projects/AGENTS.md]>"),
                              ("MCP servers", "mcp_servers", "# house_house\nlook\n# other-server\nspawn"),
                              ("another system prompt", "identity", "You are Antigravity"), ("saved notes", "memory", "x"),
                              ("files from outside", "user_information", "Active Workspaces:\n- C:\\Projects\\other\n")):
        g = check(sections=[("body", OURS), (name, text)])
        assert len(g.leaks) == 1 and extra in g.leaks[0], (name, g.leaks)
    assert "read_file" in check(tools=["mcp_house_look", "call_mcp_tool", "read_file"]).leaks[0]
    assert "mcp_other-server_spawn" in check(tools=["mcp_other-server_spawn"]).leaks[0]
    assert "ours is not in it" in check(sections=[("role", "x")], system_prompt="Tidy the room.").leaks[1]


def test_rules_in_its_own_folder_and_unknown_tags():
    assert check(sections=[("body", OURS), ("user_rules", "<RULE[C:\\work\\a2\\.agents\\rules\\x.md]>")]).leaks == []
    assert "MEMORIES" in check(messages=["<MEMORIES>\nx"]).notes[0]


def test_user_name_is_noted():
    assert "user name" in check(messages=[f"C:\\Users\\{Path.home().name}\\x"]).notes[0]


def test_an_email_address_is_noted_but_not_repeated():
    g = check(messages=["<ADDITIONAL_METADATA>\nAccount: Jo.Doe+x@mail.example.com\n</ADDITIONAL_METADATA>"])
    assert any("email" in n for n in g.notes) and "example" not in str(g.report()) and g.leaks == [], g.report()
    assert not any("email" in n for n in check(messages=["Use pkg@1.2.3 and @tool.run, 5 C @ 300 m."]).notes)


def test_a_live_run_is_checked_at_each_request():
    home, folder = tempfile.mkdtemp(), Path(tempfile.mkdtemp())
    g = iso.Guard(servers=["house"], system_prompt=OURS, folder=folder, projects=home)
    start = from_agy([{"event": "init", "conversation_id": "s1", "init": {"model": "g", "tools": ["run_command", "finish"]}}], "house")[0]
    g.event(start)   # all the tools agy has are no leak: the prompt says which ones its model gets
    assert not g.leaks and not g.file
    database(record(), home=home)
    g.look()
    assert g.file and not g.leaks
    database(record(tools=["mcp_house_look", "run_command"]), home=home)
    try:
        g.look()
    except iso.Leak as leak:
        assert "run_command" in str(leak)
    else:
        raise AssertionError("not stopped")


def test_an_unreadable_prompt_is_said():
    g = iso.Guard(servers=["house"], folder=tempfile.mkdtemp(), projects=tempfile.mkdtemp())
    g.event({"type": "system", "subtype": "init", "session_id": "s1", "source": "agy"})
    g.finish()
    assert "only the stream" in g.notes[0] and not g.report()["session_file_checked"] and not g.report()["isolated"]


def test_agent_file():
    folder = Path(tempfile.mkdtemp())
    f = agy.write_agent(folder, "tester", OURS, {"house": {"command": "C:\\p.exe", "args": ["C:\\house.py"]}}, {"house": ["look", "wait"]})
    assert f == folder / ".agents" / "agents" / "tester.md"
    _, head, body = f.read_text(encoding="utf-8").split("---\n")
    head = {k: json.loads(v) for k, v in (line.split(": ", 1) for line in head.splitlines())}
    assert body.strip() == OURS and head["excludeDefaultComponents"] is True and head["mainAgent"] is True
    assert head["inheritMcp"] is False and head["inheritCustomizations"] is False and head["tools"] == []
    assert head["mcpServers"] == [{"name": "house", "command": "C:\\p.exe", "args": ["C:\\house.py"],
                                   "tools": {"look": {"eager": True}, "wait": {"eager": True}}}]
    assert '"inheritMcp": true' not in f.read_text() and "inheritMcp: true" in agy.agent_text("x", "y", {}, allow="connectors")
    assert "inheritCustomizations: true" in agy.agent_text("x", "y", {}, allow="commands,notes,subagents")


def test_directly_shown_tools_get_the_usual_name():
    ev = {"event": "step_update", "step_update": {"step_index": 1, "state": "DONE", "step_type": "tool",
                                                  "tool_info": {"name": agy.tool_name("house", "set_heat"), "parameters": {"degrees": 70}, "output": "ok"}}}
    call = from_agy([ev], "house")[0]["message"]["content"][0]
    assert call["name"] == "mcp__house__set_heat" and call["input"] == {"degrees": 70}
