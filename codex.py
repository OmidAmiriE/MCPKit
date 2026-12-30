"""Codex CLI (OpenAI): starting a model with our own instructions and tools only, for claude_code.run() and isolation.Guard.

    cli = codex.find_cli()
    cmd = codex.command(cli, model="gpt-6-luna", instructions_file=sp, servers={"house": server_entry(...)})
    done = claude_code.run(cmd, stdin=prompt, env=codex.environment(), cwd=folder, save_to=folder / "codex_stream.jsonl",
                           convert=events.FromCodex(["house"], "gpt-6-luna"), guard=guard)

    python codex.py --login     sign the test agents in (once, in a window of your own; it opens your browser)
    python codex.py --status    are they signed in?

Codex normally makes its model a coding agent with a shell, skills, subagents, web search and more, and tells it its folder.
command() switches all of that off. The test agents have a Codex folder of their own (~/.test-agents/codex), so your
settings, notes and conversations stay out, and they need a sign-in of their own. Codex keeps that sign-in there unencrypted
(auth.json), as it does with yours.

Worked out from codex-cli 0.180.0 against a pretend API (2026-12-29); tests/test_real_codex.py does that again. Good to know:
- It gives a program's MCP server only a few variables of the environment: put what the server needs in its server_entry.
- An AGENTS.md in its own folder reaches the model even with notes switched off, so environment() refuses to start then.
- Its models normally get one tool that runs JavaScript, and have to search for the MCP tools. catalog() makes them get the tools
  themselves, as Claude and Gemini do. list_mcp_resources and two like it always come along; they only reach the run's servers.
- One start is one turn. The total of a resumed conversation has the earlier turns in it (steps.py takes them off again), and leaves
  the summaries Codex makes out.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __package__:   # started as a file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpkit import isolation, signin

# What Codex has switched on by itself, by the extra that lets it in; None: its own tools, never on.
FEATURES = {"connectors": ("apps", "plugins", "remote_plugin"), "hooks": ("hooks",), "subagents": ("multi_agent",),
            "memory": ("memories",), "commands": ("skill_mcp_dependency_install",),
            None: ("shell_tool", "unified_exec", "shell_snapshot", "view_image", "image_generation", "browser_use", "browser_use_external",
                   "browser_use_full_cdp_access", "in_app_browser", "in_app_chat", "computer_use", "sleep_tool", "goals", "tool_suggest",
                   "workspace_dependencies")}
SETTINGS = {"approval_policy": "never", "include_permissions_instructions": False, "include_environment_context": False,
            "include_apps_instructions": False, "include_collaboration_mode_instructions": False, "history.persistence": "none",
            "analytics.enabled": False, "feedback.enabled": False, "check_for_update_on_startup": False,
            "tools.experimental_request_user_input.enabled": False, "tools.update_plan.enabled": False}
NOTES = ("AGENTS.md", "AGENTS.override.md")


def home():
    """The test agents' own Codex folder: their sign-in and their conversations."""
    return signin.folder() / "codex"


def find_cli():
    """Codex's program itself. npm's codex.cmd would spoil quotes in the arguments, so it is not used."""
    found = shutil.which("codex.exe")
    if found:
        return found
    shim = shutil.which("codex")
    if shim and Path(shim).suffix.lower() not in (".cmd", ".ps1") and sys.platform != "win32":
        return shim
    if shim:
        packages = Path(shim).parent / "node_modules" / "@openai"
        found = next(iter(sorted(packages.glob("**/vendor/*/bin/codex.exe"))), None)
        if found:
            return str(found)
    own = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe"
    return str(own) if own.exists() else None


def environment(base=None, *, allow=(), **more):
    """An env dict for a run: without the variables of a Claude session, and without keys or settings for OpenAI, so only the
    sign-in in the Codex folder counts. An extra that comes from your own setup (such as "settings") means your Codex folder."""
    allow = isolation.allowed(allow)
    env = dict(os.environ if base is None else base) if "session" in allow else isolation.clean_env(base)
    env = {k: v for k, v in env.items() if not k.upper().startswith(("CODEX_", "OPENAI_"))}
    folder = Path.home() / ".codex" if signin.FROM_YOUR_SETUP & allow else home()
    folder.mkdir(parents=True, exist_ok=True)
    found = [str(folder / n) for n in NOTES if (folder / n).exists()]
    if found and "notes" not in allow:
        raise isolation.NotIsolated(f"Codex would give its model {', '.join(found)}, whatever the settings say. Move it away.")
    return {**env, "CODEX_HOME": str(folder), **{k: str(v) for k, v in more.items()}}


def _toml(value):
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(str(k))}={_toml(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(map(_toml, value)) + "]"
    return json.dumps(value if isinstance(value, (bool, int, float)) else str(value), ensure_ascii=False)


def catalog(cli, model):
    """The path of a model list in which this model gets its tools directly. Codex's own list, so it follows its version."""
    done = subprocess.run([str(cli), "debug", "models"], env=environment(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=60)
    try:
        known = json.loads(done.stdout)["models"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError(f"Codex gave no list of models: {done.stderr.strip()[-300:]}") from None
    mine = [m for m in known if m.get("slug") == model]
    if not mine:
        raise ValueError(f"Codex doesn't know the model {model}. It has: {', '.join(m['slug'] for m in known if m.get('visibility') == 'list')}")
    mine[0].update(tool_mode="direct", supports_search_tool=False, experimental_supported_tools=[], apply_patch_tool_type=None)
    text = json.dumps({"models": mine})
    f = home() / f"tools-direct-{hashlib.sha256(text.encode()).hexdigest()[:12]}.json"   # another content is another file: runs may start at once
    if not f.exists():
        handle, new = tempfile.mkstemp(dir=home(), suffix=".new")
        with open(handle, "w", encoding="utf-8") as out:
            out.write(text)
        try:
            os.replace(new, f)
        except PermissionError:   # Windows: another run just made the same file and is reading it
            os.unlink(new)
    return f


def command(cli, *, model, instructions_file, servers=None, allow=(), effort=None, compact_tokens=None, resume=None,
            tool_timeout=900, startup_timeout=60, extra=()):
    """The argv for one run; the prompt goes in through stdin.

    instructions_file: a file with the system prompt. servers: {name: claude_code.server_entry(...)}: the run ends at once if one
    doesn't start, and their tools run without asking. allow: extras by name (isolation.EXTRAS).
    effort: one the model has (low, medium, high, ...). compact_tokens: summarise the conversation at about this many tokens.
    resume: the id of a conversation to go on with. The timeouts are in seconds, for one tool call and for a server's start."""
    allow = isolation.allowed(allow)
    text = Path(instructions_file).resolve()
    if not text.read_text(encoding="utf-8").strip():
        raise ValueError(f"{text} is empty: Codex would use its own instructions")
    settings = {**SETTINGS, "model_instructions_file": str(text), "model_catalog_json": str(catalog(cli, model)),
                "tool_output_token_limit": 25000}   # Claude Code's limit for a tool's reply; Codex's own is 10,000
    if compact_tokens:
        settings["model_auto_compact_token_limit"] = int(compact_tokens)
    if "notes" not in allow:
        settings["project_doc_max_bytes"] = 0
    if "commands" not in allow:
        settings.update({"skills.bundled.enabled": False, "skills.include_instructions": False})
    for name, entry in (servers or {}).items():
        settings[f"mcp_servers.{name}"] = {**{k: entry[k] for k in ("command", "args", "env") if k in entry}, "required": True,
                                           "default_tools_approval_mode": "approve", "startup_timeout_sec": startup_timeout,
                                           "tool_timeout_sec": tool_timeout, "tool_input_schema_max_bytes": 1000000}
    cmd = [str(cli), "exec", "--json", "--skip-git-repo-check", "--strict-config", "--sandbox", "read-only", "--model", model,
           "--web-search", "disabled"]
    if effort:
        cmd += ["--effort", effort]
    if not resume:   # a resumed conversation keeps these, and Codex refuses to be told again
        cmd += ["--service-tier", "default"]   # some models would take the faster, dearer tier by themselves
    if "settings" not in allow:
        cmd += ["--ignore-user-config", "--ignore-rules"]
    if "subagents" not in allow and not resume:
        cmd += ["--no-subagents"]
    for extra_name, features in FEATURES.items():
        if extra_name not in allow:
            cmd += [x for f in features for x in ("--disable", f)]
    cmd += [x for k, v in settings.items() for x in ("-c", f"{k}={_toml(v)}")]
    return cmd + list(extra) + (["resume", resume] if resume else []) + ["-"]


def session_file(session_id, folder=None):
    """Codex's own record of a conversation, or None."""
    return next((Path(folder or home()) / "sessions").glob(f"*/*/*/rollout-*-{session_id}.jsonl"), None) if session_id else None


def signed_in(cli=None):
    cli = cli or find_cli()
    return bool(cli) and subprocess.run([str(cli), "login", "status"], env=environment(), stdin=subprocess.DEVNULL, capture_output=True, timeout=60).returncode == 0


def main(argv=None):
    args, cli = sys.argv[1:] if argv is None else argv, find_cli()
    if args not in (["--login"], ["--status"]):
        print("python codex.py --login | --status")
        return 2
    if not cli:
        print("Codex CLI is not installed (npm install -g @openai/codex).")
        return 1
    if args == ["--login"]:
        return subprocess.run([cli, "login"], env=environment()).returncode
    print("The test agents are signed in to Codex." if signed_in(cli) else "The test agents are not signed in to Codex: python codex.py --login")
    return 0


if __name__ == "__main__":
    sys.exit(main())
