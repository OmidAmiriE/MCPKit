"""Keeping a test agent apart from everything but its own prompt, its own tools and the test's inputs.

An agent that is being tested must not see notes, CLAUDE.md files, memory, git status, your settings or your connectors:
it may find the answers there, and its result can't be compared. Three layers, all on unless you choose otherwise:

    folder = workplace("a1")                                  # an empty folder with a name that says nothing (C:\\work\\a1)
    cmd = claude_code.command(cli, ..., allow_servers=["house"])        # switches everything else off
    env = claude_code.environment()                                     # and leaves your own session's variables out
    guard = Guard(servers=["house"], system_prompt=text, folder=folder) # looks at what the agent was really given
    done = claude_code.run(cmd, env=env, cwd=folder, guard=guard)       # raises Leak and stops the run if it got more
    guard.report()                                                      # what it was given, for the run's record

For Antigravity CLI (agy.py) and Codex CLI (codex.py) the start is another one; the check is the same.

To give an agent something more, name it, in all three places: allow=("git", "hooks"). EXTRAS lists the names. What was
allowed is in the report, so a run with extras is not mistaken for an isolated one.

A saved run can be checked too:   python isolation.py --servers house <session or stream .jsonl, Codex rollout, agy conversation .db> ...
"""
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

EXTRAS = {
    "settings": "your user, project and local settings files",
    "commands": "skills and slash commands",
    "connectors": "MCP servers that aren't the run's own, your claude.ai connectors included",
    "memory": "Claude Code's saved notes (auto memory)",
    "notes": "instruction files such as CLAUDE.md",
    "git": "git status, recent commits and git instructions",
    "hooks": "text from hooks",
    "subagents": "the list of agents it can start",
    "files": "files from outside its own folder",
    "session": "the variables of the Claude session that starts the run",
}
NOTE_FILES = ("CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", "GEMINI.md", ".git", ".mcp.json", ".claude", ".agents")
# Variables of a running Claude session (its id, your email address, its switches). These few are your own setup, not the session's.
_SESSION = re.compile(r"^(CLAUDE|MCP_|AI_AGENT$)", re.I)
_KEEP = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_GIT_BASH_PATH"}
# What Claude Code records about a session that holds nothing of yours.
_PLAIN = {"budget_usd", "command_permissions", "credential_org", "critical_system_reminder", "date", "deferred_tools_record",
          "environment", "model", "read_truncation_notice", "remote_session_change", "silent_turn_reminder", "structured_output",
          "thinking_drop", "total_tokens_reminder"}
_ANSWER = "StructuredOutput"   # how Claude Code takes an answer in a set form; not a tool that reaches anything
# Seen in the prompt of an agent of our own that names no tools (agy 1.6.4): the resources of its MCP servers, its own background tasks.
_AGY_ALWAYS = ("list_resources", "read_resource", "manage_task")
_AGY_TAGS = {"USER_REQUEST", "ADDITIONAL_METADATA", "USER_SETTINGS_CHANGE", "SYSTEM_MESSAGE"}   # what agy puts around a message
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@(?:[\w-]+\.)+[a-z]{2,}\b", re.I)
# Comes with every MCP server in Codex (0.180.0); they reach only the run's servers.
_CODEX_ALWAYS = ("list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource")
# What Codex writes at the start of the things it adds to a conversation, and the extra it belongs to (None: only noted).
_CODEX_ADDED = (("notes", "# AGENTS.md instructions"), ("commands", "<skills_instructions>"), ("connectors", "<apps_instructions>"), ("connectors", "<plugins_instructions>"),
                ("subagents", "<multi_agent"), ("hooks", "<hook"), ("memory", "<memor"), (None, "<environment_context>"), (None, "<permissions instructions>"))
# What stands before the system prompt in every request of Claude Code.
_LABEL = re.compile(r"x-anthropic-billing-header:|You are (a Claude agent, built on|Claude Code, Anthropic's official CLI)[^\n]*$")
_PLACEHOLDER = "DeferredToolPlaceholder"   # in the tool list of a request; it does nothing
# What Claude Code writes above the things it adds to a conversation (2.1.357).
_ADDED = (("git", re.compile(r"^(# )?gitStatus\b|^This is the git status", re.M)),
          ("notes", re.compile(r"^Contents of [^\n]+\.md\b|instructions are shown below", re.M)),
          ("commands", re.compile(r"^The following skills are available", re.M)),
          ("hooks", re.compile(r"^SessionStart hook|hook additional context:", re.M)))
_REQUESTS = "mcpkit-requests-"
_FILES = {"file", "compact_file_reference", "edited_text_file", "pdf_reference", "at_mention_reference"}


class NotIsolated(RuntimeError):
    """The start folder is not fit for a test agent."""


class Leak(RuntimeError):
    """The agent was given something that was not allowed. .guard has the details."""

    def __init__(self, guard):
        self.guard = guard
        super().__init__("Stopped: the agent was given more than its own prompt and tools. " + "; ".join(guard.leaks)
                         + ". Allow it by name if you want it to have this.")


def allowed(allow):
    """allow as a set. An unknown name is an error, so a typing mistake can't pass for a choice."""
    allow = {allow} if isinstance(allow, str) else set(allow or ())
    allow = {name for a in allow for name in re.split(r"[,\s]+", a) if name}
    wrong = sorted(allow - set(EXTRAS))
    if wrong:
        raise ValueError(f"unknown: {', '.join(wrong)}. You can allow: {', '.join(EXTRAS)}")
    return allow


def clean_env(base=None):
    """The environment without the variables of the Claude session that starts the run."""
    return {k: v for k, v in dict(os.environ if base is None else base).items()
            if k.upper() in _KEEP or not _SESSION.match(k)}


def workplace(name="a1", root=None, own=(), allow=()):
    """An empty folder for the agent to start in, made if needed. It is outside every project and its name says nothing.

    name=None makes a new folder each time, for agents that work with files (two may start in the same second).
    root: MCPKIT_WORKPLACE, else a folder called work on the drive this kit is on.
    own: names of things the launcher itself puts there. Anything else in it, or a notes file or a git repository in it or
    in a folder above it, raises NotIsolated."""
    allow = allowed(allow)
    folder = Path(root or os.environ.get("MCPKIT_WORKPLACE") or Path(Path(__file__).resolve().anchor) / "work").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder / name if name else Path(tempfile.mkdtemp(prefix="w", dir=folder))
    folder.mkdir(exist_ok=True)
    extra = sorted(p.name for p in folder.iterdir() if p.name not in own)
    if extra and "files" not in allow:
        raise NotIsolated(f"{folder} should be empty, but holds {', '.join(extra[:5])}. Move it away, or choose another folder.")
    found = [p / n for p in folder.parents for n in NOTE_FILES if (p / n).exists()
             and p / n != Path.home() / ".claude"]   # yours for every folder alike, so moving the start folder doesn't change it
    found = [p for p in found if ("git" if p.name == ".git" else "connectors" if p.name == ".mcp.json" else "notes") not in allow]
    if found:
        raise NotIsolated(f"An agent in {folder} could see {', '.join(map(str, found))}. Move the start folder (MCPKIT_WORKPLACE).")
    return folder


def _same(text):
    return re.sub(r"\s+", " ", text or "").strip()


class Guard:
    """Looks at what the agent was given: in the run's stream, in the session file Claude Code keeps, which also has what
    the stream leaves out (connectors, git status, the system prompt, and all of them again after a summary), and in the
    requests themselves. The session file is a diary: it can list things that were not sent. The requests are what was sent.
    For agy that is the database it keeps of each conversation (agy.py), for Codex its own record of one (codex.py).

    servers: the run's own MCP servers. builtin_tools: Claude Code's own tools it may have ("" none, None any).
    system_prompt: the text it should have; None accepts the one it starts with, but not a change.
    resumed: it continues an earlier session. Claude Code then keeps the instructions that session started with, even when
    it is given newer ones (seen 2026-12-24), so those are accepted too and the report says so.
    folder: where it starts. hide: folders whose paths should not turn up in its tool results (counted, not stopped).
    stop=False only collects (for reading saved runs)."""

    def __init__(self, servers=(), builtin_tools="", allow=(), system_prompt=None, folder=None, hide=(), projects=None, stop=True,
                 resumed=False):
        self.servers, self.allow, self.stop = set(servers), allowed(allow), stop
        self.builtin = None if builtin_tools is None else {t for t in re.split(r"[,\s]+", builtin_tools) if t}
        self.prompt = _same(system_prompt) if system_prompt else None
        self.folder, self.projects = Path(folder).resolve() if folder else None, projects
        self.setup, self.own_signin = None, False   # Claude Code's setup folder in this run, when it isn't yours
        self.hide = [_slashes(h) for h in hide]
        self.leaks, self.notes, self.chosen, self.paths = [], [], [], 0
        self.session_id, self.file, self._read, self._rest, self.tools, self.starts = None, None, 0, b"", 0, 0
        self._lock = threading.RLock()   # run() looks from a second thread too, for the time nothing is printed
        self.resumed, self._first = resumed, None   # _first: the instructions the session started with
        self._full = False   # a request with a system prompt was seen
        self.requests, self.sent = None, 0   # the folder with the saved requests, and how many were read
        self.agy = self.codex = False   # an agy or Codex run, known by its first event
        self.codex_home = None   # the Codex folder of this run, when it isn't the usual one
        self._asked = {}   # id -> name of a tool that isn't the run's own, until its result says whether it had it

    # ----- what counts -----
    def _found(self, extra, what):
        """One thing it was given beyond its own prompt and tools."""
        text = f"{EXTRAS[extra] if extra in EXTRAS else extra}: {what}"
        kept = self.chosen if extra in self.allow else self.leaks
        if text not in kept:
            kept.append(text)

    def _note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _tool(self, name):
        """The extra a tool belongs to, or None if it is one of the run's own."""
        if self.agy and (name == "call_mcp_tool" or name in _AGY_ALWAYS or name.startswith(tuple(f"mcp_{s}_" for s in self.servers))):
            return None
        if self.agy and name.startswith("mcp_") and not name.startswith("mcp__"):
            return "connectors"
        if self.codex and (name in _CODEX_ALWAYS or name.startswith("mcp__codex__") and name[12:] in _CODEX_ALWAYS):
            return None
        if name.startswith("mcp__"):
            return None if name.split("__")[1] in self.servers else "connectors"
        return None if self.builtin is None or name in self.builtin or name == _ANSWER else "a built-in tool"

    def _tools(self, names, how):
        for extra in ("connectors", "a built-in tool"):
            wrong = [n for n in names if self._tool(str(n)) == extra]
            if wrong:
                self._found(extra, f"{', '.join(map(str, wrong[:3]))}{f' and {len(wrong) - 3} more' if len(wrong) > 3 else ''} {how}")

    # ----- the stream -----
    def event(self, ev):
        """One event of the run's stream. Raises Leak at the first thing that isn't allowed."""
        kind = ev.get("type")
        with self._lock:
            if kind == "system" and ev.get("subtype") == "init":
                self._init(ev)
            elif kind == "assistant":
                self._used(ev)
            elif kind == "user":
                self._results(ev)
            self.look()

    def _used(self, ev):
        """Calls of tools that aren't the run's own. A call alone is not a leak: models also mistype names, or ask for a
        tool they don't have. It counts when the call works."""
        for b in _blocks(ev):
            if b.get("type") == "tool_use" and self._tool(str(b.get("name"))):
                self._asked[b.get("id")] = str(b.get("name"))

    def _init(self, ev):
        self.starts += 1
        self.session_id = ev.get("session_id") or self.session_id
        self.tools = len(ev.get("tools") or []) or self.tools
        self._tools(ev.get("tools") or [], "on offer")
        self.codex = ev.get("source") == "codex"
        self.agy = ev.get("source") == "agy"   # the tools it names at the start are all it has, not what its model gets
        others = [s.get("name") for s in ev.get("mcp_servers") or [] if s.get("name") not in self.servers]
        if others:
            self._found("connectors", ", ".join(map(str, others[:5])))
        count = max(len(ev.get("skills") or []), len(ev.get("slash_commands") or []))
        if count:
            self._found("commands", f"{count} switched on")
        plugins = [p.get("name") if isinstance(p, dict) else p for p in ev.get("plugins") or []]
        plugins = [str(p) for p in plugins if not str(p).startswith("cc-plugin-")]   # those come with Claude Code
        if plugins:
            self._found("settings", "plugins " + ", ".join(plugins[:5]))
        if ev.get("memory_paths"):
            paths = ev["memory_paths"]
            self._found("memory", "switched on, " + ", ".join(map(str, paths.values() if isinstance(paths, dict) else paths)))
        if self.folder and ev.get("cwd") and Path(ev["cwd"]).resolve() != self.folder:
            self._found("files", f"it started in {ev['cwd']}, not in {self.folder}")

    def _results(self, ev):
        for b in _blocks(ev):
            name = self._asked.pop(b.get("tool_use_id"), None) if b.get("type") == "tool_result" else None
            if name and b.get("is_error"):
                self._note(f"it asked for {name}, which it doesn't have")
            elif name:
                self._tools([name], "used")
            if b.get("type") == "tool_result" and self.hide:
                text = _slashes(json.dumps(b.get("content"), ensure_ascii=False))
                n = sum(text.count(h) for h in self.hide)
                if n:
                    self.paths += n

    # ----- the requests -----
    @contextmanager
    def saving_requests(self, env=None):
        """The environment that makes Claude Code save each request it sends, for the length of a run. They hold the whole
        conversation and your email address, so each is deleted once it is read, and the folder at the end. The exporters
        are off: nothing is sent anywhere."""
        top = Path(tempfile.gettempdir())
        for old in top.glob(_REQUESTS + "*"):   # left by a run that was cut off (power, Task Manager)
            try:
                if time.time() - old.stat().st_mtime > 2 * 86400:
                    shutil.rmtree(old, ignore_errors=True)
            except OSError:
                pass
        self.requests = Path(tempfile.mkdtemp(prefix=_REQUESTS, dir=top))
        from mcpkit import signin
        given = os.environ if env is None else env
        self.setup, self.codex_home, self.own_signin = given.get("CLAUDE_CONFIG_DIR"), given.get("CODEX_HOME"), signin.used(given)
        env = {k: v for k, v in dict(os.environ if env is None else env).items() if not k.upper().startswith("OTEL_")}
        env.update(CLAUDE_CODE_ENABLE_TELEMETRY="1", OTEL_LOG_RAW_API_BODIES=f"file:{self.requests}",
                   OTEL_LOGS_EXPORTER="none", OTEL_METRICS_EXPORTER="none", OTEL_TRACES_EXPORTER="none")
        try:
            yield env
        finally:
            folder, self.requests = self.requests, None
            for _ in range(20):   # Windows lets go of a stopped program's files a moment later
                shutil.rmtree(folder, ignore_errors=True)
                if not folder.exists():
                    break
                time.sleep(0.1)
            else:
                self._note(f"the saved requests could not be deleted: {folder}")

    def _look_requests(self):
        for f in sorted(self.requests.glob("*.json")) if self.requests else ():
            try:
                body = json.loads(f.read_bytes()) if f.name.endswith(".request.json") else None
                f.unlink()
            except (OSError, ValueError):   # still being written: the next look has it
                continue
            if isinstance(body, dict):
                self.request(body)

    def request(self, body):
        """One request as it was sent to the model."""
        self.sent += 1
        self._shape(body)
        added = []   # Claude Code's own messages; what the user or a tool says is not searched
        for m in body.get("messages") or []:
            for text in _texts(m.get("content")):
                added += [text] if m.get("role") == "system" else re.findall(r"<system-reminder>(.*?)</system-reminder>", text, re.S)
        added = "\n".join(added)
        for extra, mark in _ADDED:
            hit = mark.search(added)
            if hit:
                self._found(extra, f"\"{added[hit.start():].splitlines()[0][:60]}\" in a request")
        others = sorted({s for s in re.findall(r"^mcp__(.+?)__", added, re.M) if s not in self.servers})
        if others:
            self._found("connectors", f"tools of {', '.join(others[:5])} in a request")
        if "Available agent types" in added and not (self.builtin or set()) & {"Agent", "Task"}:
            self._found("subagents", "a list of them in a request")
        if "email address is" in added:
            self._note("Claude Code told it your email address")
        else:
            self._email("Claude Code", added, *_texts(body.get("system")))
        if "Primary working directory:" in added and self.builtin == set():   # an agent with file tools needs it
            self._note("Claude Code told it its folder, Windows version and shell (claude_code.HIDE_DETAILS no longer works?)")

    def _email(self, cli, *texts):
        """Notes an email address in what the CLI gave the model, unless it is in our own instructions. The address itself is not
        repeated. Tool results and the model's own words are not searched."""
        ours = (self.prompt or "").lower()
        if any(a.lower() not in ours for text in texts for a in _EMAIL.findall(text)):
            self._note(f"there is an email address in what {cli} gave it (yours, unless it is in the task)")

    def _shape(self, body):
        """The system prompt and tools of a request. Signed in, only the first request of a conversation has them: the next
        ones say "continue from message X" and send what is new (thread, 2.1.357). So none at all is fine after a full one."""
        self._tools([t["name"] for t in body.get("tools") or [] if t.get("name") and t["name"] != _PLACEHOLDER], "on offer")
        system = _same(" ".join(t for t in _texts(body.get("system")) if not _LABEL.match(t.strip())))
        if self.prompt and (system or not self._full):
            self._system(system)
        self._full = self._full or bool(system)

    # ----- the session file -----
    def look(self, final=False):
        """Read what is new in the session file (or agy's database), then stop the run if anything was not allowed."""
        with self._lock:
            self._look(final)

    def _look(self, final):
        if self.agy:
            self._look_agy()
        elif self.codex:
            from mcpkit import codex
            self.file = self.file or codex.session_file(self.session_id, self.projects or self.codex_home)
            self.own_signin = bool(self.codex_home) and Path(self.codex_home) == codex.home()
        elif self.file is None and self.session_id and self.folder:
            from mcpkit.claude_code import project_dir
            f = project_dir(self.folder, self.projects or (Path(self.setup) / "projects" if self.setup else None)) / f"{self.session_id}.jsonl"
            self.file = f if f.exists() else None
        if self.file and not self.agy:
            with open(self.file, "rb") as f:
                f.seek(self._read)
                new = f.read()
            self._read += len(new)
            *lines, self._rest = (self._rest + new).split(b"\n")   # a line still being written waits for the next look
            if final and self._rest:
                lines, self._rest = lines + [self._rest], b""
            (self._codex_rows if self.codex else self.rows)(lines)
        if not self.agy:
            self._look_requests()
        if self.leaks and self.stop:
            raise Leak(self)

    def _look_agy(self, database=None):
        """agy's own record of the prompt: instructions, tools, skills, rules, and all of them again at each request."""
        from mcpkit import agy
        database = database or (agy.conversation(self.session_id, self.projects) if self.session_id else None)
        now = agy.given(database, self._read or None) if database else None
        if not now:
            return
        self.file, self._read, self.tools = Path(database), now["record"], len(now["tools"])
        self._tools(now["tools"], "on offer")
        always = [t for t in now["tools"] if t in _AGY_ALWAYS]
        if always:
            self._note(f"agy also gives it {', '.join(always)}, which reach nothing outside the run")
        own_words, unknown = [], []
        for name, text in now["sections"].items():
            body = _same(re.sub(r"^\s*(<[^<>\n]+>|#+ .*)|</[^<>\n]+>\s*$", "", text))
            if self.prompt and body and body in self.prompt:
                continue
            if name == "user_information":
                other = [f for f in agy.folders(text) if self.folder and Path(f).resolve() != self.folder]
                if other:
                    self._found("files", f"it works in {', '.join(other[:3])}")
            elif name == "mcp_servers":
                other = [s for s in agy.servers_named(text) if s not in self.servers | {f"{s}_{s}" for s in self.servers}]
                if other:
                    self._found("connectors", ", ".join(other[:5]))
            elif name in ("skills", "slash_commands"):
                self._found("commands", f"agy's {name.replace('_', ' ')}")
            elif name == "subagents":
                self._found("subagents", "agy's own")
            elif name == "user_rules":
                other = [f for f in agy.rule_files(text) if not self.folder or self.folder not in Path(f).resolve().parents]
                if other or not agy.rule_files(text):
                    self._found("notes", ", ".join(other[:3]) or "rules")
            elif re.search("memor|knowledge", name):
                self._found("memory", name)
            else:
                own_words.append(name)
        if own_words:
            self._found("another system prompt", f"agy's own instructions ({', '.join(own_words[:4])}"
                        + (f" and {len(own_words) - 4} more)" if len(own_words) > 4 else ")"))
        self._email("agy", now["system"], *(m["text"] for m in now["messages"] if m["role"] == 1))
        system = _same(now["system"])
        if not now["sections"] and system:
            self._system(system)
        elif self.prompt and self.prompt not in system:
            self._found("another system prompt", "ours is not in it")
        for m in now["messages"]:
            unknown += [t for t in re.findall(r"^<([A-Z][A-Z_]{3,})>", m["text"], re.M) if t not in _AGY_TAGS] if m["role"] == 1 else []
        for tag in dict.fromkeys(unknown):
            self._note(f"agy added something to a message that this check doesn't know: {tag}")
        user = Path.home().name
        if user and re.search(rf"[\\/]Users[\\/]+{re.escape(user)}\b", now["system"] + " ".join(m["text"] for m in now["messages"]), re.I):
            self._note("agy told it your Windows user name, in the paths of its own folders")

    def _codex_rows(self, lines):
        """Rows of Codex's own record of a conversation: its instructions, tools and every message, as they are sent. (That they
        are the same is tested in tests/test_real_codex.py.)"""
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            p = row.get("payload") if isinstance(row, dict) else None
            if not isinstance(p, dict):
                continue
            if row.get("type") == "session_meta":
                text = _same((p.get("base_instructions") or {}).get("text"))
                self._email("Codex", text)
                self._system(text)
                if self.folder and p.get("cwd") and Path(p["cwd"]).resolve() != self.folder:
                    self._found("files", f"it started in {p['cwd']}, not in {self.folder}")
            elif row.get("type") == "response_item":
                self._codex_item(p)
            elif row.get("type") == "compacted":
                for item in p.get("replacement_history") or []:
                    self._codex_item(item)

    def _codex_item(self, item):
        if item.get("type") == "additional_tools":
            names = []
            for t in item.get("tools") or []:
                space = t.get("name") if t.get("type") == "namespace" else None
                names += [x.get("name") if space == "functions" else f"{space}__{x.get('name')}" for x in t.get("tools") or []] if space else [t.get("name") or t.get("type")]
            self.tools = len(names) or self.tools
            self._tools(names, "on offer")
            if set(names) & set(_CODEX_ALWAYS):
                self._note(f"Codex also gives it {', '.join(n for n in names if n in _CODEX_ALWAYS)}, which reach nothing outside the run")
        elif item.get("type") == "message" and item.get("role") in ("developer", "system", "user"):
            for b in item.get("content") or []:
                text = str(b.get("text") or "") if isinstance(b, dict) else ""
                self._email("Codex", text)
                known = next(((extra, mark) for extra, mark in _CODEX_ADDED if text.lstrip().startswith(mark)), None)
                if known and known[0]:
                    self._found(known[0], f"\"{known[1]}\" in the conversation")
                elif known:
                    self._note(f"Codex added {known[1]} to the conversation")
                elif item["role"] != "user" and _same(text) not in ("", self.prompt, self._first):
                    self._found("another system prompt", f"Codex added \"{_same(text)[:60]}\"")

    def rows(self, lines):
        """Rows of a session file: what Claude Code attached to the conversation."""
        prompt = None
        for line in lines:
            if b'"api-request-shape"' not in line and b'"attachment"' not in line and b'"tool_result"' not in line and b'"tool_use"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get("type") == "attachment" and isinstance(row.get("attachment"), dict):
                a = row["attachment"]
                if a.get("type") == "prompt_snapshot":
                    prompt = _same(" ".join(map(str, a.get("systemPrompt") or []))) or prompt
                else:
                    self._attached(a)
            elif row.get("type") == "api-request-shape" and isinstance(row.get("shape"), dict):
                self._shape(row["shape"])   # the prompt and tools of the requests after it, word for word
            elif self.starts == 0:   # a saved session read by itself; in a live run the stream has these
                if row.get("type") == "assistant":
                    self._used(row)
                elif row.get("type") == "user":
                    self._results(row)
            if prompt is not None:
                self._system(prompt)
                prompt = None

    def _system(self, prompt):
        if self._first is None:
            self._first = prompt
            if self.prompt is None:
                self.prompt = prompt
            elif self.resumed and prompt != self.prompt:
                self._note("it keeps the instructions its session started with, not the ones it was given now")
        if prompt != self.prompt and not (self.resumed and prompt == self._first):
            self._found("another system prompt", f"it starts \"{prompt[:60]}\"")

    def _attached(self, a):
        kind = a.get("type")
        if kind == "session_context":
            for key, value in (a.get("context") or {}).items():
                if key == "gitStatus":
                    self._found("git", "status and recent commits")
                elif key == "userEmail":
                    self._note("Claude Code told it your email address")
                elif key != "currentDate" and value:
                    self._note(f"session context this check doesn't know: {key}")
        elif kind == "instructions":
            names = [str(f.get("path") or f.get("filename") or f) if isinstance(f, dict) else str(f) for f in a.get("files") or []]
            self._found("notes", ", ".join(names[:3]) or "instruction files")
        elif kind == "deferred_tools_delta":
            self._tools(a.get("addedNames") or [], "on offer")
        elif kind == "mcp_instructions_delta":
            others = [n for n in a.get("addedNames") or [] if n not in self.servers]
            if others:
                self._found("connectors", f"instructions of {', '.join(map(str, others[:5]))}")
        elif kind in ("skill_listing", "invoked_skills"):
            self._found("commands", f"{a.get('skillCount') or len(a.get('names') or a.get('skills') or [])} skills listed")
        elif kind == "agent_listing_delta":
            if a.get("addedTypes") and not (self.builtin or set()) & {"Agent", "Task"}:
                self._found("subagents", ", ".join(map(str, a["addedTypes"][:5])))
        elif str(kind).startswith("hook_"):
            self._found("hooks", str(a.get("hookName") or a.get("hookEvent") or kind))
        elif kind in _FILES:
            path = a.get("filename")
            if path and self.folder and self.folder in Path(path).resolve().parents:
                return
            self._found("files", str(path or kind))
        elif kind not in _PLAIN:
            self._note(f"an attachment this check doesn't know: {kind}")

    # ----- the record -----
    def finish(self):
        """After the run: read the rest. Without a session file only the stream was checked, and the report says so."""
        self.look(final=True)
        if self.codex and self.file and not self.tools:
            self._note("Codex didn't record the tools of this model, so they were not checked")
        if self.requests and not self.sent and not self.agy and not self.codex:
            self._note("none of its requests could be read, so only the stream and the session file were checked")
        if not self.file and self.folder and self.session_id:
            self._note(f"no saved prompt of {'agy' if self.agy else 'Codex'} could be read, so only the stream was checked" if self.agy or self.codex else
                       "no session file was found, so only the stream " + ("and the requests were checked" if self.sent else "was checked"))

    def report(self):
        """What the agent was given, for the run's record."""
        # the streams of agy and Codex say nothing about the prompt, so without the saved one nothing was really checked
        checked = bool(self.file and self.tools) if self.codex else bool(self.file) or not self.agy
        return {"isolated": not self.leaks and not self.allow and checked, "leaks": list(self.leaks), "allowed_by_choice": list(self.chosen),
                "allow": sorted(self.allow), "notes": list(self.notes), "servers": sorted(self.servers), "tools": self.tools,
                "folder": str(self.folder) if self.folder else None, "own_signin": self.own_signin, "project_paths_in_results": self.paths,
                "session_file_checked": bool(self.file), "requests_checked": self.sent}


def _slashes(text):
    return re.sub(r"[\\/]+", "/", str(text)).lower()


def _texts(content):
    """The texts of a system prompt or a message: a string, or blocks. Tool results are left out."""
    if isinstance(content, str):
        return [content]
    return [b["text"] for b in content or [] if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]


def _blocks(ev):
    content = (ev.get("message") or {}).get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def check_saved(path, **guard):
    """A Guard that has read a saved session file or stream, or an agy conversation (nothing is stopped)."""
    g = Guard(stop=False, **guard)
    if Path(path).suffix == ".db":
        g.agy = True
        g._look_agy(path)
        if not g.file:
            g._note("no prompt could be read in it")
        return g
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    if b'"session_meta"' in lines[0]:
        g.codex, g.file = True, Path(path)
        g.finish()
        return g
    for line in lines:
        if b'"init"' in line or b'"assistant"' in line or b'"user"' in line:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("type") == "system" and ev.get("subtype") == "init":   # a stream, not a session file
                g._init(ev)
            elif isinstance(ev, dict) and g.starts:
                g.event(ev)
    if not g.starts:
        g.rows(lines)
    return g


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Check what the agent of a saved run was given.")
    ap.add_argument("files", nargs="+", help="session files (.claude/projects/...), saved streams, Codex's rollout files, or agy's conversations (.db)")
    ap.add_argument("--servers", default="", help="the run's own MCP servers, separated by commas")
    ap.add_argument("--tools", default="", help="Claude Code's own tools it was meant to have")
    ap.add_argument("--allow", default="", help="extras it was meant to have: " + ", ".join(EXTRAS))
    a = ap.parse_args(argv)
    bad = 0
    for f in a.files:
        g = check_saved(f, servers=[s for s in a.servers.split(",") if s], builtin_tools=a.tools, allow=a.allow)
        bad += bool(g.leaks)
        print(("LEAK  " if g.leaks else "clean ") + f)
        for text in g.leaks + g.notes:
            print("      " + text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
