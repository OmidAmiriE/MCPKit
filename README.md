# mcpkit

Small building blocks for giving an AI model tools, and for testing what it does with them. It is not an MCP server by itself: you build one with it.

- **Make an MCP server** from ordinary Python functions. Any app that speaks MCP can use it.
- **Run a model on it without a chat window:** Claude Code, Codex CLI, Antigravity CLI (Gemini) or a local model.
- **Keep a test fair:** the model gets only the instructions and tools you chose, not your notes, settings or memory, and each run gets a report of what it was really given.
- **Measure it:** tokens and seconds for each step, counted the same way for every model.

It needs nothing but Python 3.10 or newer (Pillow only to shrink pictures, `image_max_side`). Tools are defined once, then served over MCP, or handed to llama.cpp (OpenAI format) or the Anthropic API.

**Made and tested on Windows.** Mac and Linux have not been tried. Saving a Claude sign-in for test agents (`signin.py`) works only on Windows. The parts that start a CLI need that CLI installed and signed in, and they read files whose format isn't documented, so an update of a CLI can break them; the versions that were tried are named below.

## Start

Get the kit into your project's folder. The folder must be called `mcpkit`, in small letters:

```
git submodule add https://github.com/OmidAmiriE/MCPKit.git mcpkit
```

Without a git project: `git clone https://github.com/OmidAmiriE/MCPKit.git mcpkit`

Save this next to it as `my_server.py`:

```python
from mcpkit import Registry, ToolError

ROOMS = {"kitchen": 21.5, "attic": 14.0}
tools = Registry("house", instructions="Temperatures are in degrees Celsius.")

@tools.tool(annotations={"readOnlyHint": True})
def temperature(room: str) -> str:
    """Read the temperature of a room."""
    if room not in ROOMS:
        raise ToolError(f"No room called {room}. Rooms are: {', '.join(ROOMS)}")
    return f"{ROOMS[room]} degrees"

if __name__ == "__main__":
    tools.run()   # = StdioServer(tools).serve()
```

Try it without a model:

```python
import sys
from mcpkit.client import StdioClient

with StdioClient([sys.executable, "my_server.py"]) as house:
    print(house.text(house.call("temperature", {"room": "attic"})))
```

Then add it to your own app, for example `claude mcp add house -- python my_server.py`. A tool can also return pictures: `Result("rendered", [path_to_png])`.

`python mcpkit/tests/run.py` runs the kit's own tests. They start no model and cost nothing.

## Files

| File | What it does |
|---|---|
| `registry.py` | `Registry`: tools from typed functions (`@tools.tool()`), JSON schemas (`add`) or OpenAI-style dicts (`add_openai`); `Result` (text, pictures, error); `ToolError`; `Pins` (notices pinned to every reply until acknowledged); `CallLog` (one JSON line per call, with the gap since the previous reply); `clip`; `image_block` |
| `schema.py` | JSON schemas from type hints (Optional, list, dict, Literal, TypedDict, dataclasses, Annotated, pydantic-style models without importing pydantic); argument checks with "did you mean" and lenient number/bool parsing |
| `server.py` | `StdioServer`: MCP over stdio (protocol 2024-11-05 to 2025-11-25). Explained below |
| `client.py` | `StdioClient`: starts a server, lists and calls tools. For tests, smoke checks and local-model loops |
| `claude_code.py` | Claude Code headless: `command()` argv, `environment()` (auto-compact point, MCP timeouts), both isolated unless you allow more; `run()` (start it, feed its input, save and follow its stream as it comes, stderr apart, optional timeout, optional `guard`, `convert` for another CLI's events), `run_window()` (a session you watch, with the same guard), `Stream` (reads stream-json: tool calls, texts, result, last step's context, compactions), `SessionCosts` (per-call cost from running totals), `session_here` (resume a session made in another folder), `find_cli` |
| `isolation.py` | Keeps a test agent apart from your notes, settings, memory, git and connectors: `workplace()` (an empty start folder with a neutral name), `Guard` (looks at what the agent was really given and stops the run), `EXTRAS` (what you can allow by name). Explained below |
| `signin.py` | A sign-in of their own for test agents, so they aren't told your email address. The token is typed into your own window and kept encrypted; `environment(own_signin=True)` uses it |
| `agy.py` | Antigravity CLI (Gemini): `write_agent()` starts its model with our instructions and tools instead of agy's own, `given()` reads the prompt agy saved |
| `codex.py` | Codex CLI (OpenAI): `command()` and `environment()` start its model with our instructions and tools only, `catalog()` gives it the tools directly, `python codex.py --login` signs the test agents in. Explained below |
| `events.py` | One event format for every way of running a model (Claude Code's stream-json): `Writer` for our own loops, `FromAgy` / `from_agy` for Antigravity CLI streams, `FromCodex` for Codex CLI streams, `summary()` (model, session, turns, cost, tokens, time, error), `Totals` (a local run's calls, tokens and model time) and `spent()` (a run's effort in words, the same for a local and a paid run) |
| `steps.py` | What each step of a finished run took: tokens (output with its thinking, new input, saved to and read from the cache), seconds and tools, for Claude Code, agy and Codex. `record()` and `save()`, or `python steps.py <stream .jsonl>`. It checks that the steps add up to the run's own total, and starts no model. Save it right after a run: Claude Code deletes old sessions |
| `model.py` | One local-model call, `Model(...).call()` with 3 tries, `max_tokens` kept within what the context has left, thinking on/off per role (llama-server's template switch or LM Studio's `reasoning_effort`), sampling per role, call logs (`llm_call` with speed figures, `llm_error`, `llm_cut_off` with how repetitive a cut-off reply was), and hooks: `before_call` (wake a parked model), `after_call` (a GPU check), `after_fail` (reload). `estimate_tokens`, `thinking_switch`, `timings` |
| `context.py` | Rules that keep a conversation small and current: `prune_images` (only the newest pictures), `prune_failures` (old failed code runs shrink to one line), `prune_repeats` (identical read-only results fold), `fold_old` (old tool results fold into a running log written by a summary call, once there is enough to fold: `least`), `settled`, `Repeats` (a call made again with nothing changed) |
| `local_loop.py` | `LocalLoop`: a local model using an MCP server's tools through `model.py`, writing the common event format. Local tools (`LocalTool`), a stop test, a nudge and a give-up when it stops calling tools, a debrief, pictures from tools passed on; `context.py`'s rules by setting (`keep_images`, `read_only`, `fold_at`), compaction with the model's own summary (`compact_at`), and hooks (`prepare`, `before_call`) |
| `review.py` | What went wrong with the tools in a saved run: `python review.py <run folder>` (or `-m mcpkit.review`) lists failures per tool, repeated mistakes, refused arguments, unused tools and what the agent wrote about them. A `review.json` next to the kit adds your project's own words for failure and file names. Reads the common stream format and `chat.jsonl` logs; starts no model |
| `codecheck.py` | Checking agent-written code: `syntax()` (with caret, any Python version), `free_names()` (names defined nowhere), `bound_names`, `looks_dynamic`, `close()` / `key_hint()` / `name_hint()` (the real names closest to a wrong one), `user_lines()` (the agent's lines in a traceback), `signature()` / `called()` / `returns()` (how the functions on the failing line are called and what they give back), `last_frame()` (which helper it broke in), `looked_in()` (which dict a missing key was looked up in), `error_line()` / `error_kind()` (the line that says what went wrong, and the same without names and numbers), `listing()` (every problem in one reply). Loads nothing slow, for sandbox workers |
| `tests/` | `python tests/run.py` runs them all with no test framework (pytest also works). `test_official_client.py` drives the server with the official MCP client; `test_real_claude.py` starts the real Claude Code against a pretend API on this PC (no model, no login, no cost), among decoy notes, skills, hooks, memory, git and connectors; skipped where Claude Code isn't installed. `test_real_codex.py` does the same with the real Codex. The official-client test is skipped where the `mcp` package isn't installed |

## What the server does for every project

- **stdout is protected:** while serving, `print()` goes to stderr. Call `guard_stdout()` first if modules print at import time.
- **Slow starts:** `setup=` runs once before the first `tools/list` or `tools/call`, so `initialize` answers at once. A failed setup is reported, not a crash.
- **Long calls:** calls run off the reading thread, so `ping` and cancellation are answered during a long call. They run one at a time by default. Use `concurrent=True` for tools that guard their own state, such as a server whose `wait()` must not hold up another call.
- **Bad arguments:** these are refused before the tool runs, with "did you mean": `volme: there is no such argument. Did you mean volume?`. Names that belong inside another argument get the right form: `line, speed: there is no such argument. Put them inside targets: targets={"line": 90, "speed": 70}`. Numbers sent as text (`"0.5"`) are accepted. Dict-defined tools can switch this off (`validate=False`).
- **Errors:** `ToolError` returns its own text. Exceptions listed in `errors={Type: fn}` get their own reply (e.g. "Stopped: usage limit. End your session now."). Any other exception is logged to stderr and answered with `Server error: Type: message`.
- **Pictures:** a `Result` carries paths, bytes or ready blocks. `image_max_side=` shrinks them to PNG.
- **Progress:** `progress(done, total, message)` from inside a tool, when the client asked for it.
- `after_call=[hooks]` change results (pinned notices, nudges). `log=CallLog(path)` records calls. `max_text=` cuts long replies.
- Text results are sent once. The official SDK copies them into `structuredContent` too.

## Test agents are isolated

An agent under test sees its own prompt, its own tools and the test's inputs, nothing else. Working agents, the ones that build these projects, are not started through this kit and keep reading everything.

```python
from mcpkit import claude_code, isolation

ALLOW = ()                                   # extras, by name: ("git",), ("hooks", "memory"), ...
folder = isolation.workplace("a1", allow=ALLOW)                       # an empty folder, outside every project
cmd = claude_code.command(cli, prompt, system_prompt=SP, mcp_config=cfg, allow_servers=["house"], allow=ALLOW)
env = claude_code.environment(allow=ALLOW)
guard = isolation.Guard(servers=["house"], system_prompt=SP, folder=folder, allow=ALLOW)
try:
    done = claude_code.run(cmd, env=env, cwd=folder, guard=guard)
except isolation.Leak as leak:               # stopped; str(leak) says what it was given
    ...
save(guard.report())                         # with every run, so runs with extras aren't compared with isolated ones
```

- **Extras you can allow:** `settings`, `commands`, `connectors`, `memory`, `notes`, `git`, `hooks`, `subagents`, `files`, `session`. A name that doesn't exist is an error. Claude Code's own tools are chosen with `builtin_tools`, the agent's servers with `allow_servers`.
- **agy (Gemini)** normally gives its model a coding assistant's instructions, tools, skills and subagents. Start it with an agent file of our own: `agy.write_agent(folder, "tester", SP, {"house": server_entry(...)}, {"house": [tool names]})` and `--agent tester`. The check then reads the whole prompt from the database agy keeps of each conversation (`~/.gemini/antigravity-cli/conversations/<id>.db`). Seen in a live start on 2026-12-26 (agy 1.6.4): only our line and our tools were left, plus the local time, the model's name and three small tools that agy seems to add itself (`list_resources`, `read_resource`, `manage_task`). Such an agent may also lack agy's automatic summary of a long conversation (not tried; the longest run so far used 85,000 of 512,000 tokens).
- **Codex (OpenAI)** normally makes its model a coding agent with a shell, skills, subagents and web search. `codex.command()` switches all of it off, and the test agents have a Codex folder of their own (`~/.test-agents/codex`), so they need their own sign-in, once: `python codex.py --login`, in a window of your own.

  ```python
  cmd = codex.command(codex.find_cli(), model="gpt-6-luna", instructions_file=sp, servers={"house": claude_code.server_entry(...)})
  done = claude_code.run(cmd, stdin=prompt, env=codex.environment(), cwd=folder, save_to=folder / "codex_stream.jsonl",
                         convert=events.FromCodex(["house"], "gpt-6-luna"), guard=guard)      # resume=<session id> for a debrief
  ```

  The check reads Codex's own record of the conversation (`sessions/.../rollout-*.jsonl`), which has the instructions, tools and messages as they are sent. Tried with 0.180.0 against a pretend API, and once for real (2026-12-29, GPT-6 Luna, one tool call): isolated, and the steps add up. Not tried for real yet: a long run, a summary, a debrief. GPT-5.5 doesn't record its tools, so its report never says "isolated". What a server needs from the environment goes in its `server_entry`: Codex doesn't pass the rest on.
- **The check** reads three things for Claude Code, at the start, after every event (so also after a summary or a resume) and at the end: the stream, the session file Claude Code keeps, and each request as it was sent to the model. The stream leaves out connectors, git status and a changed system prompt. The session file is a diary whose `attachment` lines can list things that were not sent; its `api-request-shape` lines hold the exact prompt and tools. The requests are the real thing; `requests_checked` in the report says how many were read.
- **The saved requests** come from Claude Code's own `OTEL_LOG_RAW_API_BODIES`, which `run(guard=...)` switches on with every exporter off, so nothing is sent anywhere. They hold the whole conversation and your email address: each is deleted once it is read, and their folder (`mcpkit-requests-*` in the temp folder) when the run ends. One left by a run that was cut off is deleted by a later run, after two days.
- **The advisor** is switched off (`CLAUDE_CODE_DISABLE_ADVISOR_TOOL`). It lets the agent ask a second, stronger model, and a signed-in session was offered it even with `--tools ""`. No saved test session had used it.
- **Folder, Windows version, shell and model name** are not told to the agent (`CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO`, not documented, works in 2.1.357). If that stops working, the report has a note. For an agent that works with files: `environment(system_details=True)`.
- **A resumed session** keeps the instructions it started with, even when it is given newer ones. The check accepts that (`resumed=True`) and says so in the report.
- **What it can't do:** it stops an agent that has already been given something; that run is lost, but not counted.
- **Your email address:** Claude Code tells every session that is signed in with your login, and the report notes it. There is no switch (2.1.357): it comes from the account entry in Claude Code's setup folder. So test agents can have a sign-in of their own: a setup folder without an account (`~/.test-agents/setup`) and a token. Make it with `claude setup-token` and save it with `python signin.py`, both in a window of your own, never through a chat. A launcher asks for it with `environment(own_signin=True)`; without a saved token, or with an extra that comes from your own setup (such as `settings` or `memory`), the agent gets your login as before. The report says which (`own_signin`). Claude Code doesn't pass the token on to MCP servers (tried with 2.1.357). In a real 10-second Haiku start on 2026-12-27 none of its 3 requests held an address, and no account entry was written. A longer run would still show it in the report's notes. agy and Codex don't tell it (21 saved agy runs and one Codex run, 2026-12-29). For all three, the report notes any email address the CLI gives the model, in whatever words, except one in our own instructions; tool results are not searched.
- **The start folder** is `work\<name>` on the drive the kit is on (`workplace(None)`: a new one each time); `MCPKIT_WORKPLACE` names another place. It is refused if it holds anything, or if a folder above it has a `CLAUDE.md`, a git repository or the like.
- **After an update of Claude Code,** run `python tests/run.py real_claude` (about 5 s). It fails if a switch stopped working or the guard no longer recognises something, and says when the version is newer than the last one that was also looked at signed in. It can't show what needs a login: claude.ai connectors, the advisor, requests that continue a conversation.
- **After an update of Codex,** run `python tests/run.py real_codex` (about 10 s); it works the same way. An unknown switch or setting stops Codex at the start, so nothing is quietly left on.
- **Check an old run:** `python isolation.py --servers house <session or stream .jsonl, a Codex rollout, or an agy conversation .db>`.

## Using it in a project

As a git submodule, the kit stays inside the project's folder and updates only when the project chooses:

```
git submodule update --remote <path>/mcpkit   # take a newer mcpkit
git submodule update --init                   # after a fresh clone of the project
```

The folder that holds `mcpkit` must be on Python's path; it is when your script lies next to it.

Parts load when first used (`from mcpkit import codecheck` doesn't load the server).

## Changing the kit

- Other projects use this code, so a change must be reliable. Make the smallest one that properly fixes the problem, and fix it here, not in a project's copy.
- Standard library only, Python 3.10 or newer.
- Run `python tests/run.py` afterwards. It starts no real model and costs nothing.

## Licence

MIT, see `LICENSE`.
