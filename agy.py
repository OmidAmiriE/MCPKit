"""Antigravity CLI (agy): starting a model with our own instructions only, and reading what it was really given.

agy normally puts its model in a coding assistant's role, with its own instructions, tools, skills and subagents. A custom
agent can leave all of that out:

    write_agent(folder, "tester", "You look after a house.", {"house": server_entry(...)}, tools)
    [agy, "-p", prompt, "--agent", "tester", ...]            # with folder as the start folder

agy saves each conversation in a database of its own. The newest record there has the whole prompt, which its stream
doesn't show; given() reads it. The format isn't documented: it was worked out from agy 1.6.4 (2026-12-26). If it changes,
given() returns None, and isolation.Guard says that it couldn't check.
"""
import json
import re
import sqlite3
from pathlib import Path

from mcpkit import isolation


def tool_name(server, tool):
    """What agy calls a tool of an MCP server that it shows its model directly."""
    return f"mcp_{server}_{tool}"


def agent_text(name, instructions, servers, tools=None, allow=(), description="Does the task it is given."):
    """An agent file (.agents/agents/<name>.md) with these instructions and these MCP servers, and nothing of agy's own.

    servers: {name: claude_code.server_entry(...)}. tools: {server: [tool names]}, all it should have: they are shown to the
    model with their descriptions, as Claude Code does. agy keeps others for a tool that such an agent doesn't have.
    allow: extras by name (isolation.EXTRAS). "connectors" adds your own MCP servers. agy has one switch for skills, rules
    and subagents together, so name all three: "commands", "notes", "subagents"."""
    allow = isolation.allowed(allow)
    entries = []
    for server, entry in servers.items():
        eager = {t: {"eager": True} for t in (tools or {}).get(server, ())}
        entries.append({"name": server, **entry, **({"tools": eager} if eager else {})})
    # JSON is valid YAML, so a path with backslashes needs no care of its own
    head = {"name": name, "description": description, "mainAgent": True, "subagent": False,
            "excludeDefaultComponents": True,   # agy's own instructions and tools
            "inheritMcp": "connectors" in allow, "inheritCustomizations": {"commands", "notes", "subagents"} <= allow,
            "tools": [],   # agy's own; naming one it doesn't have here (call_mcp_tool, say) stops it from starting
            "mcpServers": entries}
    return "---\n" + "".join(f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in head.items()) + f"---\n{instructions.strip()}\n"


def write_agent(folder, name, *args, **kw):
    """Put the agent file in the start folder (only when it differs). Returns its path."""
    f, text = Path(folder) / ".agents" / "agents" / f"{name}.md", agent_text(name, *args, **kw)
    if not f.exists() or f.read_text(encoding="utf-8") != text:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8", newline="\n")
    return f


# ---------- what the model was given ----------

def conversation(session_id, home=None):
    """The database of a conversation (it may not exist yet)."""
    return Path(home or Path.home() / ".gemini" / "antigravity-cli") / "conversations" / f"{session_id}.db"


def _varint(b, i):
    value = shift = 0
    while True:
        x = b[i]
        i += 1
        value |= (x & 127) << shift
        shift += 7
        if x < 128:
            return value, i


def _fields(b):
    """The (number, value) pairs of one protobuf message; a value is an int or bytes."""
    i, out = 0, []
    while i < len(b):
        key, i = _varint(b, i)
        kind = key & 7
        if kind == 0:
            value, i = _varint(b, i)
        else:
            size, i = _varint(b, i) if kind == 2 else ({1: 8, 5: 4}[kind], i)
            value = b[i:i + size]
            if len(value) < size:
                raise ValueError("cut off")
            i += size
        out.append((key >> 3, value))
    return out


def _all(fields, number):
    return [v for n, v in fields if n == number and isinstance(v, bytes)]


def _text(fields, number):
    return b"".join(_all(fields, number)[:1]).decode("utf-8", "replace")


def _prompt(record):
    """One record as {"system", "sections", "tools", "messages"}, or None if it holds no prompt."""
    for call in _all(_fields(record), 1):
        f = _fields(call)
        if not _all(f, 1) and not _all(f, 8):
            continue   # agy keeps the prompt in the newest record only; the others have just the token counts
        sections, messages = {}, []
        for s in map(_fields, _all(f, 16)):
            sections[_text(s, 1)] = _text(s, 2)
        for m in map(_fields, _all(f, 2)):
            messages.append({"role": next((v for n, v in m if n == 2 and isinstance(v, int)), None), "text": _text(m, 3)})
        return {"system": _text(f, 1), "sections": sections, "tools": [_text(_fields(t), 1) for t in _all(f, 8)], "messages": messages}
    return None


def given(database, last=None):
    """What the model was given in its newest request: {"system": its instructions, "sections": {name: text} (the same in
    parts), "tools": [names], "messages": [{"role", "text"}], "record": n}. None if there is nothing (readable) yet, or
    nothing newer than last (the "record" of an earlier answer). It only reads, also while agy is writing."""
    if not Path(database).exists():
        return None
    try:
        db = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
        try:
            for idx, size in db.execute("select idx, length(data) from gen_metadata order by idx desc").fetchall():
                if last is not None and [idx, size] == list(last):
                    return None
                found = _prompt(db.execute("select data from gen_metadata where idx = ?", (idx,)).fetchone()[0])
                if found:
                    return {**found, "record": (idx, size)}
        finally:
            db.close()
    except (sqlite3.Error, ValueError, IndexError, KeyError, TypeError):
        pass   # being written, or another format; the caller says so if it stays unreadable
    return None


def servers_named(section):
    """The MCP servers in the prompt's list of them."""
    return [n for n in re.findall(r"^# (\S+)", section, re.M) if not n.startswith("<")]


def rule_files(section):
    return re.findall(r"<RULE\[(.+?)\]>", section)


def folders(section):
    """The folders the prompt says it is working in."""
    listed = re.search(r"Active Workspaces:\n((?:- .*\n?)*)", section)
    return [line[2:].strip() for line in (listed.group(1).splitlines() if listed else [])]
