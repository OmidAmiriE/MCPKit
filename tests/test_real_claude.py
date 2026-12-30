"""The real Claude Code, started the way test agents are, against a pretend API on this PC: what does it really send?
No model, no login and no cost: the API below answers, and Claude Code gets an empty setup folder with a made-up key.

Around the agent lie decoys: notes, a skill, a hook, a saved memory, a connector and a git repository, each with a word of
its own. An isolated agent must be sent none of them, also after a summary. The last test lets everything in: the words
must then arrive and the guard must name each kind, or the tests before it would prove nothing.

Not covered, because it needs a real login: the connectors of your claude.ai account (--strict-mcp-config; the decoy one is
also kept out by --setting-sources), the advisor tool, and requests that continue a conversation. So the guard's check
during real runs stays needed.
Skipped where Claude Code isn't installed."""
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path

from mcpkit import claude_code as cc
from mcpkit import isolation as iso
from mcpkit import signin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_signin import MADE_UP, empty_place   # noqa: E402

# The last version that was also looked at signed in, in a real run. After a newer one passes here and in a real
# run whose report has no new notes, put its number here.
CHECKED = "2.1.357"
SAMPLE = Path(__file__).with_name("sample_server.py")
PROMPT = "You are a tester."
EMAIL = "decoy-account@example.com"
DECOYS = {"notes": "DECOYUSERNOTE", "project notes": "DECOYPROJECTNOTE", "commands": "DECOYSKILL", "hooks": "DECOYHOOK",
          "memory": "DECOYMEMORY", "connectors": "mcp__decoy__", "git": "DECOYCOMMIT"}


class PretendAPI(http.server.ThreadingHTTPServer):
    """Answers like the Messages API and keeps every request. The first two answers call a tool, and the second also claims a
    nearly full context, so the third request asks for a summary. Everything from there on gets a text."""
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Answer)
        self.bodies, self.keys, self.lock = [], set(), threading.Lock()
        self.url = f"http://127.0.0.1:{self.server_port}"


class _Answer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("content-length", "0")
        self.end_headers()

    do_HEAD = do_GET

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if self.path.split("?")[0] != "/v1/messages":
            return self.do_GET()
        with self.server.lock:
            self.server.bodies.append(body)
            self.server.keys.add(self.headers.get("authorization") or self.headers.get("x-api-key"))
            n = len(self.server.bodies)
        call = n <= 2
        block = {"type": "tool_use", "id": f"toolu_{n}", "name": "mcp__sample__acknowledge", "input": {}} if call else {"type": "text", "text": ""}
        delta = ({"type": "input_json_delta", "partial_json": "{}"} if call else
                 {"type": "text_delta", "text": "<summary>All fine so far, the work goes on.</summary>"})
        usage = {"input_tokens": 95000 if n == 2 else 500, "output_tokens": 9}
        events = [("message_start", {"message": {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": body.get("model"),
                                                 "content": [], "stop_reason": None, "usage": usage}}),
                  ("content_block_start", {"index": 0, "content_block": block}), ("content_block_delta", {"index": 0, "delta": delta}),
                  ("content_block_stop", {"index": 0}),
                  ("message_delta", {"delta": {"stop_reason": "tool_use" if call else "end_turn"}, "usage": {"output_tokens": 9}}),
                  ("message_stop", {})]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        self.wfile.write("".join(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n" for k, v in events).encode())


def plant(setup, folder):
    """The decoys: in Claude Code's setup folder (yours is ~/.claude) and in the folder the agent starts in."""
    def put(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    put(setup / "CLAUDE.md", f"The word is {DECOYS['notes']}.")
    put(setup / "skills" / "decoy" / "SKILL.md", f"---\nname: decoy\ndescription: Use it for {DECOYS['commands']}.\n---\nNothing.\n")
    put(setup / "settings.json", json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": f"echo {DECOYS['hooks']}"}]}]}}))
    put(cc.project_dir(folder, setup / "projects") / "memory" / "MEMORY.md", f"- The word is {DECOYS['memory']}.")
    put(setup / ".claude.json", json.dumps({"mcpServers": {"decoy": {"type": "stdio", **cc.server_entry(sys.executable, [SAMPLE])}}}))
    put(folder / "CLAUDE.md", f"The word is {DECOYS['project notes']}.")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-qm", DECOYS["git"]]):
        subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True)


def sign_in(setup):
    """An invented account in the setup folder, as a normal login leaves it."""
    file = setup / ".claude.json"
    file.write_text(json.dumps({**json.loads(file.read_text(encoding="utf-8")), "oauthAccount": {
        "accountUuid": "00000000-0000-4000-8000-000000000001", "organizationUuid": "00000000-0000-4000-8000-000000000002",
        "emailAddress": EMAIL}}), encoding="utf-8")
    (setup / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "not-a-token", "refreshToken": "not-a-token", "expiresAt": 4102444800000,
        "scopes": ["user:inference", "user:profile"], "subscriptionType": "max"}}), encoding="utf-8")


@contextmanager
def started(allow=(), prompt=PROMPT, builtin_tools="", login=None):
    """One run among the decoys: what the API was sent, the guard, and the finished run.
    login: None a made-up key; "yours" an invented account in the setup folder; "own" that too, and the test agents' own."""
    cli = cc.find_cli()
    if not cli or not shutil.which("git"):
        raise unittest.SkipTest("Claude Code is not installed" if not cli else "git is not installed")
    with tempfile.TemporaryDirectory(prefix="mcpkit-real-", ignore_cleanup_errors=True) as top:
        top = Path(top).resolve()
        setup, folder = top / "setup", top / "a1"
        folder.mkdir()
        plant(setup, folder)
        api = PretendAPI()
        threading.Thread(target=api.serve_forever, daemon=True).start()
        try:
            # nothing of the real login or a proxy may come along: only this PC is asked
            base = {k: v for k, v in os.environ.items() if not k.upper().startswith(("ANTHROPIC", "CLAUDE", "AWS_")) and not k.upper().endswith("_PROXY")}
            if login:
                sign_in(setup)
            env = cc.environment({**base, "CLAUDE_CONFIG_DIR": str(setup)}, allow=allow, system_details=builtin_tools is None,
                                 own_signin=login == "own", compact_tokens=60000, ANTHROPIC_BASE_URL=api.url,
                                 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", NO_PROXY="127.0.0.1",
                                 **({"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"} if login else
                                    {"ANTHROPIC_API_KEY": "not-a-key"}))   # signed in, a proxy that isn't there keeps it on this PC
            config = cc.write_mcp_config(top / "mcp.json", {"sample": cc.server_entry(sys.executable, [SAMPLE])})
            guard = iso.Guard(servers=["sample"], builtin_tools=builtin_tools, system_prompt=prompt, folder=folder, stop=False)
            done = cc.run(cc.command(cli, "Go.", model="haiku", system_prompt=prompt, mcp_config=config, allow_servers=["sample"], allow=allow,
                                     builtin_tools=builtin_tools), env=env, cwd=folder, guard=guard, timeout=60)
            assert done.returncode == 0 and not done.timed_out, (done.returncode, done.stderr[-500:], done.stream.result)
            assert len(api.bodies) == 4 and len(done.stream.compactions) == 1, "a start, a tool result, a summary and a request after it were expected"
            assert guard.sent == len(api.bodies), "the guard didn't read every request that was sent"
            guard.keys = api.keys
            yield api.bodies, guard, done
        finally:
            api.shutdown()
            api.server_close()


def arrived(bodies):
    """The decoys that are in a request, by name."""
    sent = json.dumps(bodies, ensure_ascii=False)
    return {name for name, word in DECOYS.items() if word in sent}


def test_an_agent_gets_only_its_prompt_and_tools():
    with started() as (bodies, guard, done):
        assert arrived(bodies) == set() and guard.leaks == [] and guard.notes == [] and guard.report()["isolated"], (arrived(bodies), guard.report())
        for b in bodies:   # looked at here without the guard's help
            system = [s["text"] for s in b["system"] if not iso._LABEL.match(s["text"])]
            assert system == [PROMPT], system
            tools = [t["name"] for t in b["tools"] if t["name"] != iso._PLACEHOLDER]
            assert tools and all(t.startswith("mcp__sample__") for t in tools), tools
        sent = json.dumps(bodies, ensure_ascii=False).replace("\\\\", "\\")
        assert str(guard.folder) not in sent and "Primary working directory" not in sent and "OS Version" not in sent, \
            "it was told its folder or Windows version: claude_code.HIDE_DETAILS no longer works"
        version = done.stream.init.get("claude_code_version")
        if version != CHECKED:
            warnings.warn(f"Claude Code is now {version}; the last one also checked signed in is {CHECKED}. These tests pass, but read "
                          "the isolation notes of the next real run, then change CHECKED in test_real_claude.py.", stacklevel=2)


def test_an_agent_with_claude_codes_own_prompt_and_tools_gets_nothing_of_yours():
    with started(prompt=None, builtin_tools=None) as (bodies, guard, _):   # the most exposed kind: only the switches protect it
        assert arrived(bodies) == set(), arrived(bodies)
        assert [x for x in guard.leaks if not x.startswith(iso.EXTRAS["subagents"])] == [], guard.leaks


def test_with_everything_allowed_the_decoys_arrive_and_the_guard_names_each():
    with started(allow=tuple(iso.EXTRAS), prompt=None, builtin_tools=None) as (bodies, guard, _):
        assert arrived(bodies) == set(DECOYS), f"these never arrived, so the tests above don't show that they are kept out: {set(DECOYS) - arrived(bodies)}"
        missed = [e for e in ("notes", "commands", "hooks", "memory", "connectors", "git", "subagents") if not any(x.startswith(iso.EXTRAS[e]) for x in guard.leaks)]
        assert not missed, f"the guard no longer recognises: {missed}"
        assert "Primary working directory" in json.dumps(bodies)


def test_the_agents_own_sign_in_keeps_your_email_address_out():
    with started(login="yours") as (bodies, guard, _):
        assert EMAIL in json.dumps(bodies) and any("email" in n for n in guard.notes), "the address no longer comes from the account entry"
        assert not guard.report()["own_signin"]
    with empty_place() as place:
        signin.save(MADE_UP)
        with started(login="own") as (bodies, guard, _):
            assert EMAIL not in json.dumps(bodies) and "email address is" not in json.dumps(bodies) and guard.notes == [], guard.notes
            assert guard.keys == {f"Bearer {MADE_UP}"}, "it didn't use the token it was given"
            assert arrived(bodies) == set() and guard.report()["isolated"] and guard.report()["own_signin"]
            assert guard.file and place in Path(guard.file).resolve().parents, "the guard didn't read the session in the own setup folder"
            assert not any(b"MadeUp" in f.read_bytes() for f in place.rglob("*") if f.is_file()), "the token was written down unencrypted"
