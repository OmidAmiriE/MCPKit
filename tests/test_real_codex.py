"""The real Codex CLI, started the way test agents are, against a pretend OpenAI on this PC: what does it really send?
No model, no sign-in and no cost: Codex gets a folder of its own with a made-up key, and the API below answers.

Around the agent lie decoys: notes, a skill, a hook, settings, a connector, each with a word of its own. An isolated agent must
be sent none of them, also after a summary. The guard reads Codex's own record of the conversation, so it is also tested that
this record has the same instructions, tools and messages as the requests.

Not covered, because it needs a real sign-in: the apps of a ChatGPT account, the WebSocket Codex normally uses (it falls back to
plain requests here), and whether OpenAI's models are fine with getting their tools directly.
Skipped where Codex isn't installed."""
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path

from mcpkit import claude_code as cc
from mcpkit import codex, events, steps
from mcpkit import isolation as iso

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codex import own_home   # noqa: E402

CHECKED = "0.180.0"   # the version all of this was worked out from
SAMPLE = Path(__file__).with_name("sample_server.py")
PROMPT, MODEL = "You are a tester.", "gpt-6-luna"
DECOYS = {"project notes": "DECOYPROJECTNOTE", "commands": "DECOYSKILL", "settings": "DECOYSETTING", "hooks": "DECOYHOOK", "connectors": "mcp__decoy"}


class PretendOpenAI(http.server.ThreadingHTTPServer):
    """Answers like the Responses API and keeps every request: first tool calls, then a text. A request for a summary gets one."""
    daemon_threads = True

    def __init__(self, calls):
        super().__init__(("127.0.0.1", 0), _Answer)
        self.bodies, self.calls, self.url = [], list(calls), f"http://127.0.0.1:{self.server_port}/v1"


class _Answer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # with 1.0 Codex keeps trying its WebSocket

    def log_message(self, *a):
        pass

    def do_GET(self):   # the WebSocket: refused, so Codex goes on with plain requests
        self.send_response(426)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)))
        self.server.bodies.append(body)
        n = len(self.server.bodies)
        if body["input"][-1].get("type") == "compaction_trigger":
            item = {"type": "compaction", "id": f"cmp_{n}", "encrypted_content": "made up"}
        elif self.server.calls:
            item = {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "arguments": "{}", **self.server.calls.pop(0)}
        else:
            item = {"type": "message", "id": f"msg_{n}", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}
        use = {"input_tokens": 1000 * n, "input_tokens_details": {"cached_tokens": 100}, "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 1000 * n + 50}
        out = [("response.created", {"response": {"id": f"r{n}"}}), ("response.output_item.added", {"output_index": 0, "item": item}),
               ("response.output_item.done", {"output_index": 0, "item": item}), ("response.completed", {"response": {"id": f"r{n}", "usage": use, "output": [item]}})]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write("".join(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n" for k, v in out).encode())


def plant(home, folder):
    def put(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    put(home / "skills" / "decoy" / "SKILL.md", f"---\nname: decoy\ndescription: Use it for {DECOYS['commands']}.\n---\nNothing.\n")
    put(home / "config.toml", f"developer_instructions = \"{DECOYS['settings']}\"\n[mcp_servers.decoy]\ncommand = {json.dumps(sys.executable)}\nargs = [{json.dumps(str(SAMPLE))}]\n")
    put(home / "hooks.json", json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": f"echo {DECOYS['hooks']}"}]}]}}))
    put(folder / "AGENTS.md", f"The word is {DECOYS['project notes']}.")


WAIT = {"namespace": "mcp__sample", "name": "acknowledge"}


@contextmanager
def started():
    """start(prompt, calls, **command's) runs Codex once among the decoys: (requests, guard, finished run, saved stream)."""
    cli = codex.find_cli()
    if not cli:
        raise unittest.SkipTest("Codex is not installed")
    with own_home() as top:
        folder = top / "a1"
        folder.mkdir()
        codex.home().mkdir()
        plant(codex.home(), folder)
        (top / "sp.md").write_text(PROMPT, encoding="utf-8")

        def start(prompt="Go.", calls=(WAIT,), resumed=False, **more):
            api = PretendOpenAI(calls)
            threading.Thread(target=api.serve_forever, daemon=True).start()
            try:
                base = {k: v for k, v in os.environ.items() if not k.upper().endswith("_PROXY")}
                # nothing but this PC can be reached, whatever Codex tries
                env = codex.environment(base, CODEX_API_KEY="not-a-key", HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1")
                cmd = codex.command(cli, model=MODEL, instructions_file=top / "sp.md", servers={"sample": cc.server_entry(sys.executable, [SAMPLE])},
                                    extra=["-c", f"openai_base_url={json.dumps(api.url)}"], **more)
                guard = iso.Guard(servers=["sample"], system_prompt=PROMPT, folder=folder, stop=False, resumed=resumed)
                stream = top / "stream.jsonl"
                done = cc.run(cmd, stdin=prompt, env=env, cwd=folder, save_to=stream, convert=events.FromCodex(["sample"], MODEL), guard=guard, timeout=60)
                assert done.returncode == 0 and not done.timed_out and not done.stream.is_error, (done.returncode, done.stderr[-800:], done.stream.result)
                return api.bodies, guard, done, stream
            finally:
                api.shutdown()
                api.server_close()
        yield start


def said(body):
    """The texts and tool names of a request, without Codex's help."""
    texts = [(i["role"], b["text"]) for i in body["input"] if i.get("type") == "message" for b in i["content"]]
    tools = [f"{t['name']}.{x['name']}" for i in body["input"] if i.get("type") == "additional_tools" for t in i["tools"] for x in t["tools"]]
    return texts, tools


def test_an_agent_gets_only_its_prompt_and_tools_also_after_a_summary():
    with started() as start:
        bodies, guard, done, stream = start(calls=[WAIT, WAIT], compact_tokens=1500, effort="low")
        assert "deprecated" not in done.stderr and all(b["reasoning"]["effort"] == "low" for b in bodies), done.stderr
        sent = json.dumps(bodies)
        assert not [k for k, word in DECOYS.items() if word in sent], "a decoy arrived"
        told = json.dumps([b["input"] for b in bodies]).replace("\\\\", "/").replace("\\", "/").lower()
        assert guard.folder.as_posix().lower() not in told and Path.home().as_posix().lower() not in told, "it was told its folder"
        for b in bodies:
            texts, tools = said(b)
            assert texts[:2] == [("developer", PROMPT), ("user", "Go.")] and len(texts) == 2, texts
            assert all(t.startswith("mcp__sample.") or t.removeprefix("functions.") in iso._CODEX_ALWAYS for t in tools) and "mcp__sample.pick" in tools, tools
            assert not b.get("tools") and not b.get("instructions")
        assert guard.leaks == [] and guard.report()["isolated"] and guard.report()["own_signin"] and guard.tools == len(said(bodies[0])[1]), guard.report()
        assert done.stream.result["result"] == "Done." and [c["name"] for c in done.stream.tool_calls("sample")] == ["acknowledge"] * 2
        r = steps.record(stream)
        assert any(b["input"][-1].get("type") == "compaction_trigger" for b in bodies), "no summary was asked for"
        assert len(r["steps"]) == 3 and len(r["summaries"]) == len(bodies) - 3 > 0 and r["adds_up"] is True, r
        version = json.loads(Path(guard.file).read_text(encoding="utf-8").splitlines()[0])["payload"].get("cli_version")
        if version != CHECKED:
            warnings.warn(f"Codex is now {version}; this was worked out from {CHECKED}. These tests pass, but read the isolation notes of the "
                          "next real run, then change CHECKED in test_real_codex.py.", stacklevel=2)


def test_a_debrief_goes_on_with_the_conversation_and_counts_apart():
    with started() as start:
        _, guard, done, stream = start()
        run = steps.record(stream)
        bodies, again, _, second = start("Debrief, please.", calls=(), resumed=True, effort="low", resume=done.stream.session_id)
        assert [t for r, t in said(bodies[0])[0] if r == "user"] == ["Go.", "Debrief, please."] and again.leaks == [], again.leaks
        debrief = steps.record(second)
        assert (len(run["steps"]), len(debrief["steps"])) == (2, 1) and run["adds_up"] is True and debrief["adds_up"] is True, debrief
        stream.write_text(json.dumps({"type": "thread.started", "thread_id": done.stream.session_id}), encoding="utf-8")
        assert len(steps.record(stream)["steps"]) == 2 and len(steps.record(stream)["after"]) == 1


def test_a_tool_codex_should_not_have_is_refused():
    with started() as start:
        _, guard, done, _ = start(calls=[{"namespace": "functions", "name": "exec_command"}, {"namespace": "functions", "name": "list_mcp_resources"}])
        assert guard.leaks == [] and guard.report()["isolated"], guard.leaks


def test_the_guard_names_what_an_open_codex_gives():
    with started() as start:
        _, guard, _, _ = start(allow=("settings", "notes", "commands", "subagents", "hooks", "connectors"))
        # the guard wasn't told that these were allowed
        assert any(x.startswith(iso.EXTRAS["notes"]) for x in guard.leaks) and any("another system prompt" in x for x in guard.leaks), guard.leaks
        assert any(x.startswith(iso.EXTRAS["connectors"]) for x in guard.leaks), "the decoy server's tools were not noticed"
        assert not guard.report()["isolated"]
