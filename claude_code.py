"""Running Claude Code headless against your own MCP tools, and reading what it did.

    cmd = command(find_cli(), model="haiku", system_prompt_file=sp, mcp_config=cfg_path, allow_servers=["house"],
                  stream_input=True, max_budget_usd=0.5)
    env = environment(compact_tokens=85000, mcp_timeout_ms=120000, tool_timeout_ms=900000)
    done = run(cmd, stdin=user_message(blocks), env=env, cwd=folder, save_to=folder / "stream.jsonl",
               on_event=lambda ev: ...)          # or read a saved stream: s = Stream().feed_all(text)
    done.stream.result, done.stream.session_id, done.stream.tool_calls("house"), done.stream.last_context()

The agent is isolated unless you say otherwise: no settings, skills, connectors, memory or git status. allow=("git", ...)
gives it more, by name; isolation.py has the names, the start folder and the check of what it was really given.

Everything here is plain functions over argv lists, env dicts and stream-json lines, so it is testable
without starting Claude.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import namedtuple
from pathlib import Path

from mcpkit import isolation, signin

# Claude Code keeps about this many tokens of its window back for the reply before applying the auto-compact
# percentage (measured 2026-12-24: window 100K at 80% compacted at 63K, i.e. (100K - 20K) x 80%).
COMPACT_RESERVE = 20000
MIN_WINDOW = 100000

# Keep project notes and git details out of a session, unless memory or git is allowed.
PRIVATE_ENV = {"memory": {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}, "git": {"CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1"}}
HIDE_DETAILS = "CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO"
# A tool that asks a second, stronger model for advice. A signed-in session gets it even with --tools "" (seen 2026-12-26 in a
# request; the stream doesn't list it), and then a test no longer measures the model it names.
NO_ADVISOR = {"CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"}


def compact_window(target, reserve=COMPACT_RESERVE, min_window=MIN_WINDOW):
    """(window, percent) that make Claude Code auto-compact at about target tokens."""
    window = max(min_window, int(target) + reserve)
    pct = max(1, min(100, round(100 * target / (window - reserve))))
    return window, pct


def compact_env(target, reserve=COMPACT_RESERVE, min_window=MIN_WINDOW):
    """The env vars for compact_window; {} when target is empty or 0 (Claude Code's own default then)."""
    if not target or int(target) <= 0:
        return {}
    window, pct = compact_window(int(target), reserve, min_window)
    return {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(window), "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": str(pct)}


def environment(base=None, *, allow=(), system_details=False, own_signin=False, compact_tokens=None, mcp_timeout_ms=None, tool_timeout_ms=None, **more):
    """An env dict for a run: base (default os.environ) plus the chosen settings.

    Left out unless allowed: memory, git status ("git"), and the variables of the Claude session that starts the run
    ("session"), which hold its id and your email address.
    The advisor (a second model it could ask) is off too.
    system_details: tell the agent its folder, Windows version, shell and model name. Only useful to one that works with
    files. The switch is not documented (it works in 2.1.357); if it ever stops working, the guard's report says so.
    own_signin: the test agents' own login (signin.py), which doesn't tell them your email address. Only for Claude Code, never
    for another program: the environment then holds a token. Without a saved token it is your login, as before."""
    allow = isolation.allowed(allow)
    env = dict(os.environ if base is None else base) if "session" in allow else isolation.clean_env(base)
    for extra, off in PRIVATE_ENV.items():
        if extra in allow:
            for k in off:
                env.pop(k, None)
        else:
            env.update(off)
    env.update(NO_ADVISOR)
    if own_signin:
        env.update(signin.variables(allow))
    if system_details:
        env.pop(HIDE_DETAILS, None)
    else:
        env[HIDE_DETAILS] = "1"
    env.update(compact_env(compact_tokens))
    if mcp_timeout_ms:
        env["MCP_TIMEOUT"] = str(int(mcp_timeout_ms))   # how long Claude Code waits for a server to start
    if tool_timeout_ms:
        env["MCP_TOOL_TIMEOUT"] = str(int(tool_timeout_ms))   # how long it waits for one tool call
    env.update({k: str(v) for k, v in more.items()})
    return env


def find_cli(name="claude", candidates=()):
    """The CLI's path: on PATH, else the first existing candidate, else the default user install folders."""
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    defaults = {"claude": [home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude"],
                "agy": [home / "AppData" / "Local" / "agy" / "bin" / "agy.exe"]}
    for p in [*map(Path, candidates), *defaults.get(name, [])]:
        if p.exists():
            return str(p)
    return None


def tool_prefix(server):
    """Claude Code's name prefix for a server's tools: mcp__<server>__."""
    return f"mcp__{server}__"


def server_entry(command, args=(), env=None):
    entry = {"command": str(command), "args": [str(a) for a in args]}
    if env:
        entry["env"] = dict(env)
    return entry


def mcp_config(servers):
    """{"mcpServers": ...} from {name: server_entry(...)}."""
    return {"mcpServers": dict(servers)}


def write_mcp_config(path, servers):
    Path(path).write_text(json.dumps(mcp_config(servers)), encoding="utf-8")
    return Path(path)


def command(cli, prompt=None, *, model=None, effort=None, system_prompt=None, system_prompt_file=None,
            mcp_config=None, allow=(), allow_servers=(), allowed_tools=(), builtin_tools="",
            stream_input=False, output="stream-json", verbose=True, window=False,
            max_budget_usd=None, resume=None, fork=False, session_id=None, persist_session=True, extra=()):
    """The argv for one run.

    allow: what the agent may have beyond its own prompt and tools, by name (isolation.EXTRAS). Off unless named here:
    "settings" (settings files), "connectors" (other MCP servers), "commands" (skills and slash commands).

    builtin_tools="" switches Claude Code's own tools off (only MCP tools left); None leaves them as they are.
    allow_servers: MCP servers whose tools may run without asking; allowed_tools: more --allowedTools entries.
    stream_input: the first message comes as stream-json on stdin (pictures possible) instead of prompt.
    window=True: a session you can watch and type in, for run_window(), instead of a headless one.
    session_id: the id (a uuid) a new session should get.
    """
    allow = isolation.allowed(allow)
    cmd = [str(cli)] + ([] if window else ["-p"]) + ([prompt] if prompt is not None else [])
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    if stream_input:
        cmd += ["--input-format", "stream-json"]
    if output and not window:
        cmd += ["--output-format", output]
    if verbose and not window:
        cmd += ["--verbose"]
    if system_prompt_file is not None:
        cmd += ["--system-prompt-file", str(system_prompt_file)]
    elif system_prompt is not None:
        cmd += ["--system-prompt", system_prompt]
    if builtin_tools is not None:
        cmd += ["--tools", builtin_tools]
    if "settings" not in allow:
        cmd += ["--setting-sources", ""]
    if "connectors" not in allow:
        cmd += ["--strict-mcp-config"]
    if mcp_config is not None:
        cmd += ["--mcp-config", str(mcp_config)]
    free = [tool_prefix(s).rstrip("_") for s in allow_servers] + list(allowed_tools)
    if free:
        cmd += ["--allowedTools", *free]
    if "commands" not in allow:
        cmd += ["--disable-slash-commands"]
    if max_budget_usd is not None:
        cmd += ["--max-budget-usd", f"{max_budget_usd:.2f}" if round(max_budget_usd, 2) == max_budget_usd else f"{max_budget_usd:.6f}".rstrip("0")]
    if resume:
        cmd += ["--resume", resume] + (["--fork-session"] if fork else [])
    if session_id:
        cmd += ["--session-id", str(session_id)]
    if not persist_session:
        cmd += ["--no-session-persistence"]
    return cmd + list(extra)


Finished = namedtuple("Finished", "stream returncode stderr lines seconds timed_out")


def run(cmd, *, stdin=None, env=None, cwd=None, save_to=None, append=False, on_line=None, on_event=None,
        merge_stderr=False, timeout=None, guard=None, convert=None):
    """Start a headless run and follow its stream-json output as it comes.

    stdin: text written to it and then closed (a prompt, or user_message(...) lines); None gives it no input.
    save_to: a file that gets every line as it arrives (append=True adds to it, for a resumed session).
    on_line(line) for every line, on_event(event) for every JSON event; the events also feed a Stream.
    merge_stderr: stderr goes into the stream; otherwise it is collected and returned.
    timeout: seconds before the run is killed (timed_out is then True).
    guard: an isolation.Guard. It looks at every event; if the agent was given something it may not have, the run is
    killed and isolation.Leak is raised (the lines so far are saved, and were given to on_line and on_event).
    convert: for another CLI, what turns its events into ours (events.FromCodex, events.FromAgy). on_event, the guard and the
    Stream then get the turned ones; save_to and on_line get the lines as they came.
    With a guard, Claude Code also saves each request it sends, in a folder that is gone when the run ends.
    Returns Finished(stream, returncode, stderr, lines, seconds, timed_out)."""
    if guard:
        with guard.saving_requests(env) as env:
            return _run(cmd, stdin, env, cwd, save_to, append, on_line, on_event, merge_stderr, timeout, guard, convert)
    return _run(cmd, stdin, env, cwd, save_to, append, on_line, on_event, merge_stderr, timeout, None, convert)


def _run(cmd, stdin, env, cwd, save_to, append, on_line, on_event, merge_stderr, timeout, guard, convert):
    t0, stream, lines, err = time.time(), Stream(), [], []
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, text=True, encoding="utf-8", errors="replace",
                            stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE)
    if not merge_stderr:   # read apart, so a chatty stderr can't fill its pipe and stall the run
        reader = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
        reader.start()
    killed = []
    timer = None
    if timeout:
        timer = threading.Timer(timeout, lambda: (killed.append(True), proc.kill()))
        timer.daemon = True
        timer.start()
    if stdin is not None:   # written apart, so a long input and a full output pipe can't wait on each other
        def feed():
            try:
                proc.stdin.write(stdin)
                proc.stdin.close()
            except (OSError, ValueError):   # it ended before reading its input; what it printed says why
                pass
        threading.Thread(target=feed, daemon=True).start()
    over, leaks = threading.Event(), []
    if guard:   # the agent can be given something and then think for minutes: look in between the events too
        def watch():
            while not over.wait(1.0):
                try:
                    guard.look()
                except isolation.Leak as leak:
                    leaks.append(leak)
                    proc.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
    out = None
    try:
        out = open(save_to, "a" if append else "w", encoding="utf-8") if save_to else None
        for line in proc.stdout:
            lines.append(line)
            if out:
                out.write(line)
                out.flush()
            if on_line:
                on_line(line)
            for own in _events([line]):
                for ev in convert.feed(own) if convert else [own]:
                    stream._take(ev)
                    if on_event:
                        on_event(ev)
                    if guard:
                        guard.event(ev)
        proc.wait()
        over.set()
        if leaks:
            raise leaks[0]
        if guard:
            guard.finish()
    except BaseException:   # a leak, a callback that failed, or Ctrl+C: don't leave the run going (and spending) by itself
        proc.kill()
        try:
            proc.wait(timeout=10)   # until it is really gone, it holds its folder
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        over.set()
        if out:
            out.close()
        if timer:
            timer.cancel()
    if not merge_stderr:
        reader.join(timeout=10)
    return Finished(stream, proc.returncode, "".join(err), lines, time.time() - t0, bool(killed))


def run_window(cmd, guard, *, env=None, cwd=None, every=0.5):
    """A session in this console that you watch and type in (command(window=True, session_id=guard.session_id)).
    There is no stream to follow, so the guard reads the session file while it runs; a leak closes it and raises
    isolation.Leak. Returns the exit code."""
    with guard.saving_requests(env) as env:
        return _run_window(cmd, guard, env, cwd, every)


def _run_window(cmd, guard, env, cwd, every):
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env)
    try:
        while True:
            try:
                code = proc.wait(timeout=every)
                break
            except subprocess.TimeoutExpired:
                guard.look()
            except KeyboardInterrupt:   # Ctrl+C is for the session, which uses it to stop a reply
                continue
        guard.finish()
        return code
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def user_message(content):
    """One stream-json input line: a user turn from text or a list of content blocks (text and images)."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    return json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"


# ---------- reading the output stream ----------

def _events(stdout):
    for line in (stdout.splitlines() if isinstance(stdout, str) else stdout or ()):
        try:
            ev = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(ev, dict):
            yield ev


class Stream:
    """Follows a Claude Code stream-json output, line by line."""

    def __init__(self):
        self.init, self.result, self.texts, self.tool_uses, self.compactions = {}, {}, [], [], []
        self._ctx, self._steps = None, set()

    def feed(self, line):
        """Take one line; returns the event (a dict) or None if the line isn't JSON."""
        ev = next(_events([line]), None)
        return None if ev is None else self._take(ev)

    def _take(self, ev):
        kind = ev.get("type")
        if kind == "system" and ev.get("subtype") == "init":
            self.init = ev
        elif kind == "system" and ev.get("subtype") == "compact_boundary":
            self.compactions.append(ev.get("compact_metadata") or {})
        elif kind == "assistant":
            msg = ev.get("message") or {}
            u = msg.get("usage")
            if u:   # the context of this step; a turn with tool calls has several steps, and the result sums them
                self._ctx = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
                self._steps.add(msg.get("id"))
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip():
                    self.texts.append(b["text"])
                elif b.get("type") == "tool_use":
                    self.tool_uses.append(b)
        elif kind == "result":
            self.result = ev
        return ev

    def feed_all(self, stdout):
        for ev in _events(stdout):
            self._take(ev)
        return self

    @property
    def session_id(self):
        return self.result.get("session_id") or self.init.get("session_id")

    @property
    def model(self):
        return self.init.get("model")

    def server_status(self, name):
        return next((s.get("status") for s in self.init.get("mcp_servers", []) if s.get("name") == name), "missing")

    def tool_calls(self, server=None):
        """[{"id", "name", "arguments" (JSON text)}] in order; with server, only its tools, with the prefix taken off."""
        pre = tool_prefix(server) if server else ""
        return [{"id": b.get("id"), "name": str(b.get("name", ""))[len(pre):], "arguments": json.dumps(b.get("input") or {})}
                for b in self.tool_uses if str(b.get("name", "")).startswith(pre)]

    def last_context(self):
        """(tokens in the context of the turn's last step, number of steps)."""
        return self._ctx, len(self._steps)

    @property
    def is_error(self):
        return bool(self.result.get("is_error")) or not self.result


def mcp_calls(stdout, server):
    """The calls of one MCP server's tools in a stream, in order (prefix taken off)."""
    return Stream().feed_all(stdout).tool_calls(server)


def last_context(stdout):
    return Stream().feed_all(stdout).last_context()


def result_event(stdout):
    """The last "result" event of a stream ({} if none)."""
    found = {}
    for ev in _events(stdout):
        if ev.get("type") == "result":
            found = ev
    return found


class SessionCosts:
    """Claude Code reports total_cost_usd as the session's running total; a resumed session keeps adding to it.
    call_usd(result) gives this call's own share."""

    def __init__(self):
        self.seen = {}

    def call_usd(self, result):
        total = result.get("total_cost_usd")
        if total is None:
            return None
        sid = result.get("session_id")
        before = self.seen.get(sid, 0.0) if sid else 0.0
        if sid:
            self.seen[sid] = max(total, before)
        return max(0.0, total - before)


def project_dir(cwd, projects=None):
    """Where Claude Code keeps the sessions of a working folder."""
    projects = Path(projects) if projects else Path.home() / ".claude" / "projects"
    return projects / re.sub(r"[^A-Za-z0-9]", "-", str(Path(cwd).resolve()))


def session_here(sid, cwd, projects=None):
    """Claude Code keeps sessions per working folder; a session made in another folder is copied next to this one
    so --resume finds it. The original stays where it is. Returns the copy's path."""
    projects = Path(projects) if projects else Path.home() / ".claude" / "projects"
    here = project_dir(cwd, projects)
    if (here / f"{sid}.jsonl").exists():
        return here / f"{sid}.jsonl"
    found = next(projects.glob(f"*/{sid}.jsonl"), None)
    if not found:
        raise FileNotFoundError(f"session {sid} not found under {projects}")
    here.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found, here / found.name)
    return here / found.name
