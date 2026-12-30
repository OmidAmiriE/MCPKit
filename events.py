"""One event format for every way of running a model: Claude Code's stream-json, one JSON object per line.

Claude Code writes it itself. Our own loops (a local model over llama.cpp) write it with Writer, and other CLIs'
streams are turned into it (FromAgy, FromCodex), so the same monitors, viewers and summaries read every run.

    w = Writer(print_line)                       # or Writer(file), or Writer() for stdout
    w.init(model, servers={"house": "connected"})
    w.assistant(text="...", tool_uses=[tool_use(id, "mcp__house__wait", {"seconds": 5})], usage=usage(1200, 40), msg_id="local-1")
    w.tool_results([(id, "result text", False)])
    w.compacted()
    w.result("last words", turns=12, cost_usd=0.0)

The events (only the fields readers use):
    {"type": "system", "subtype": "init", "model", "session_id", "mcp_servers": [{"name", "status"}]}
    {"type": "assistant", "message": {"id", "model", "role": "assistant", "content": [text | tool_use blocks], "usage"}}
    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id", "content", "is_error"}]}}
    {"type": "system", "subtype": "compact_boundary"}
    {"type": "result", "is_error", "result", "num_turns", "total_cost_usd", "session_id", "usage", "duration_ms", "duration_api_ms"}
(duration_ms: the whole run; duration_api_ms: the part spent waiting for the model.)
"""
import json
import sys


def usage(prompt_tokens=0, completion_tokens=0, cache_read=0, cache_write=0):
    """Token counts the way Claude Code reports them (prompt_tokens: everything sent that was not read from cache)."""
    return {"input_tokens": prompt_tokens, "output_tokens": completion_tokens,
            "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_write}


class Totals:
    """What a run on a local model came to: calls, tokens and the seconds spent waiting for the model. It costs no
    dollars, so this is what can be compared with a paid run. add() takes an OpenAI-style usage, whose prompt_tokens
    include the ones reused from the cache."""

    def __init__(self):
        self.calls, self.prompt, self.cached, self.output, self.seconds = 0, 0, 0, 0, 0.0

    def add(self, usage=None, seconds=0.0):
        """One reply. usage None: a call that failed; only its time counts."""
        self.seconds += seconds
        if usage is not None:
            self.calls += 1
            self.prompt += usage.get("prompt_tokens") or 0
            self.cached += cached_tokens(usage)
            self.output += usage.get("completion_tokens") or 0

    def usage(self):
        return usage(self.prompt - self.cached, self.output, self.cached)


def codex_usage(u):
    """Codex's counts as Claude Code would give them: its input has the cached part in it. The output has the thinking in it, as here."""
    read, write = u.get("cached_input_tokens") or 0, u.get("cache_write_input_tokens") or 0
    return usage(max(0, (u.get("input_tokens") or 0) - read - write), u.get("output_tokens") or 0, read, write)


def cached_tokens(openai_usage):
    """The part of prompt_tokens a server says it reused (llama-server: prompt_tokens_details.cached_tokens)."""
    n = (openai_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return min(n, openai_usage.get("prompt_tokens") or 0)


def tool_use(call_id, name, arguments):
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


class Writer:
    """Writes events as JSON lines. out: a callable taking one line (without newline), a text file, or None for stdout."""

    def __init__(self, out=None, model=None, session_id=None):
        self.out, self.model, self.session_id = out, model, session_id

    def emit(self, event):
        f = None if callable(self.out) else self.out or sys.stdout
        line = json.dumps(event, ensure_ascii=False)
        # Readers expect UTF-8. A Windows pipe has the system's code page instead, which garbles or refuses many characters:
        # there (and for half characters, which UTF-8 refuses) the line is written with \\u escapes, the same JSON.
        encoding = (getattr(f, "encoding", None) or "utf-8").lower().replace("-", "").replace("_", "")
        try:
            line.encode("utf-8")
            plain = encoding in ("utf8", "utf8sig")
        except UnicodeEncodeError:
            plain = False
        if not plain:
            line = json.dumps(event)
        if f is None:
            self.out(line)
        else:
            f.write(line + "\n")
            f.flush()
        return event

    def init(self, model=None, servers=None, **more):
        """servers: {name: status} of the MCP servers the run has."""
        self.model = model or self.model
        ev = {"type": "system", "subtype": "init", "model": self.model}
        if self.session_id:
            ev["session_id"] = self.session_id
        ev["mcp_servers"] = [{"name": n, "status": s} for n, s in (servers or {}).items()]
        return self.emit({**ev, **more})

    def assistant(self, text=None, tool_uses=(), usage=None, msg_id=None, model=None, **more):
        content = ([{"type": "text", "text": text}] if text else []) + list(tool_uses)
        msg = {"id": msg_id, "model": model or self.model, "role": "assistant", "content": content}
        if usage is not None:
            msg["usage"] = usage
        return self.emit({"type": "assistant", "message": msg, **more})

    def tool_results(self, results):
        """results: [(tool_use_id, text, is_error)]."""
        content = [{"type": "tool_result", "tool_use_id": i, "content": t, "is_error": bool(e)} for i, t, e in results]
        return self.emit({"type": "user", "message": {"role": "user", "content": content}})

    def compacted(self, **metadata):
        ev = {"type": "system", "subtype": "compact_boundary"}
        if metadata:
            ev["compact_metadata"] = metadata
        return self.emit(ev)

    def result(self, text="", is_error=False, turns=None, cost_usd=None, **more):
        ev = {"type": "result", "is_error": bool(is_error), "result": text, **more, "num_turns": turns, "total_cost_usd": cost_usd}
        if self.session_id and "session_id" not in ev:
            ev["session_id"] = self.session_id
        return self.emit(ev)


class FromAgy:
    """Turns Antigravity CLI (agy) stream-json events into the events above, one agy event at a time:
        conv = FromAgy("house"); for ev in agy_events: for out in conv.feed(ev): ...
    agy reports steps (user_input, agent_response with text deltas, tool calls through call_mcp_tool) and a result."""

    def __init__(self, server=None):
        self.server, self.session_id, self.model = server, None, None
        self._text, self._tools_seen = {}, set()
        self.steps = 0   # model steps (replies and tool calls): agy's own num_turns counts user inputs, so it says 1

    def name(self, info):
        """(tool name, arguments) of an agy tool call, named the way Claude Code names them."""
        params = info.get("parameters") or info.get("arguments") or info.get("args") or info.get("input") or {}
        name = info.get("name") or info.get("tool_name") or ""
        if self.server and name.startswith(f"mcp_{self.server}_"):   # a tool agy shows its model directly (agy.py)
            return f"mcp__{self.server}__{name[len(self.server) + 5:]}", params if isinstance(params, dict) else {"value": params}
        if name == "call_mcp_tool" and isinstance(params, dict) and params.get("ToolName"):
            server = str(params.get("ServerName") or self.server or "")
            server = self.server or server   # agy names plugin servers <plugin>_<server>; keep one name
            return f"mcp__{server}__{params['ToolName']}", params.get("Arguments") or {}
        return name, params if isinstance(params, dict) else {"value": params}

    def feed(self, ev):
        kind = ev.get("event")
        if kind == "init":
            init = ev.get("init") or {}
            self.session_id, self.model = ev.get("conversation_id"), init.get("model")
            servers = [{"name": self.server, "status": "connected"}] if self.server else []
            return [{"type": "system", "subtype": "init", "model": self.model, "session_id": self.session_id,
                     "mcp_servers": servers, "source": "agy", "own_tools": init.get("tools") or []}]
        if kind == "step_update":
            su = ev.get("step_update") or {}
            step, state, stype = su.get("step_index"), su.get("state"), su.get("step_type")
            if stype == "agent_response":
                if su.get("text_delta"):
                    self._text[step] = self._text.get(step, "") + su["text_delta"]
                if state in ("DONE", "ERROR"):
                    u = su.get("usage") or {}
                    text = self._text.pop(step, "")
                    self.steps += 1
                    msg = {"id": f"agy-{step}", "model": self.model, "role": "assistant",
                           "content": [{"type": "text", "text": text}] if text.strip() else [],
                           "usage": usage(u.get("input_tokens") or 0, u.get("output_tokens") or 0,   # agy's output has the thinking in it
                                          u.get("cache_read_tokens") or 0)}
                    return [{"type": "assistant", "message": msg}]
            elif stype == "tool":
                info = su.get("tool_info") or {"name": su.get("tool_name")}
                out = []
                if step not in self._tools_seen:
                    self._tools_seen.add(step); self.steps += 1
                    name, args = self.name(info)
                    out.append({"type": "assistant", "message": {"id": f"agy-tool-{step}", "model": self.model, "role": "assistant",
                                                                 "content": [tool_use(f"agy-{step}", name, args)]}})
                if state in ("DONE", "ERROR"):
                    text = info.get("output") or info.get("error") or su.get("error")
                    if text is None:   # agy hides a long result from its model too: it only gets the name of a file
                        text = "(agy showed no output here; a long one goes to a file, and the model only sees the file's name)"
                    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
                    out.append({"type": "user", "message": {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": f"agy-{step}", "content": text, "is_error": state == "ERROR"}]}})
                return out
            return []
        if kind == "result":
            res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
            ok = res.get("status") in (None, "SUCCESS")
            denied = res.get("denied_actions") or []
            error = res.get("error") or (f"denied actions: {denied}" if denied else None)
            return [{"type": "result", "is_error": bool(error) or not ok, "result": error or res.get("response") or "",
                     "num_turns": self.steps or res.get("num_turns"), "agy_turns": res.get("num_turns"), "total_cost_usd": None,
                     "session_id": res.get("conversation_id") or self.session_id,
                     "duration_ms": int((res.get("duration_seconds") or 0) * 1000), "usage": res.get("usage"), "source": "agy"}]
        return []


class FromCodex:
    """Turns the events of codex exec --json into the events above, one at a time, like FromAgy.
    servers: the run's MCP servers (Codex doesn't start without them, so they are connected). model: Codex doesn't say it.
    Tokens come only with the result. When a conversation was resumed, they have its earlier turns in them."""

    def __init__(self, servers=(), model=None):
        self.servers, self.model, self.session_id, self.steps = list(servers), model, None, 0
        self.last = ""   # the last thing it said
        self._started = set()

    def _call(self, item):
        """(name, arguments) of anything the model used. What isn't an MCP tool keeps Codex's own name for it."""
        kind = item.get("type")
        if kind == "mcp_tool_call":
            return f"mcp__{item.get('server')}__{item.get('tool')}", item.get("arguments") or {}
        return str(item.get("tool") or kind), {k: item[k] for k in ("command", "query", "changes", "prompt") if item.get(k)}

    def _result(self, item):
        """(text, failed) of a finished call."""
        failed = item.get("status") in ("failed", "declined", "interrupted") or bool(item.get("error"))
        if item.get("error"):
            return str((item["error"] or {}).get("message") or item["error"]), True
        parts = (item.get("result") or {}).get("content")
        if parts is None:
            return str(item.get("aggregated_output") or item.get("status") or ""), failed
        return "\n".join(p["text"] if p.get("type") == "text" else f"({p.get('type')})" for p in parts), failed

    def _said(self, block):
        self.steps += 1
        return {"type": "assistant", "message": {"id": f"codex-{self.steps}", "model": self.model, "role": "assistant", "content": [block]}}

    def feed(self, ev):
        kind, item = ev.get("type"), ev.get("item") or {}
        if kind == "thread.started":
            self.session_id = ev.get("thread_id")
            return [{"type": "system", "subtype": "init", "model": self.model, "session_id": self.session_id,
                     "mcp_servers": [{"name": s, "status": "connected"} for s in self.servers], "source": "codex"}]
        if kind == "error" or item.get("type") == "error":   # such as "Reconnecting...": the run goes on, and turn.failed says if not
            return [{"type": "system", "subtype": "warning", "message": ev.get("message") or item.get("message")}]
        if kind in ("item.started", "item.completed"):
            if item.get("type") in ("agent_message", "reasoning"):
                text = item.get("text") or ""
                if kind == "item.started" or not text.strip():
                    return []
                if item["type"] == "reasoning":
                    return [self._said({"type": "thinking", "thinking": text})]
                self.last = text
                return [self._said({"type": "text", "text": text})]
            call, out = f"codex-{self.session_id}-{item.get('id')}", []
            if call not in self._started:
                self._started.add(call)
                out.append(self._said(tool_use(call, *self._call(item))))
            if kind == "item.completed" and item.get("type") != "tool_call":   # Codex doesn't say how that one ended
                text, failed = self._result(item)
                out.append({"type": "user", "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": call, "content": text, "is_error": failed}]}})
            return out
        if kind in ("turn.completed", "turn.failed"):
            failed = kind == "turn.failed"
            return [{"type": "result", "is_error": failed, "result": ((ev.get("error") or {}).get("message") or "the turn failed") if failed else self.last,
                     "num_turns": self.steps, "total_cost_usd": None, "session_id": self.session_id,
                     "usage": codex_usage(ev["usage"]) if ev.get("usage") else None, "source": "codex"}]
        return []


def from_agy(events, server=None):
    """All of an agy stream (dicts) as events of the common format."""
    conv = FromAgy(server)
    return [out for ev in events for out in conv.feed(ev)]


def tokens(u):
    """{"read", "cached", "written"} from a result's usage, Claude Code's or agy's field names; None when there is none.
    read: everything the model was sent, cached included; written: its thinking included, which both already count as output."""
    if not u:
        return None
    cached = u.get("cache_read_input_tokens") or u.get("cache_read_tokens") or 0
    return {"read": (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0), "cached": cached,
            "written": u.get("output_tokens") or 0}


def short(n):
    """1234567 -> 1.2M, 45300 -> 45k, 4530 -> 4.5k."""
    for size, letter in ((1e6, "M"), (1e3, "k")):
        if n >= 0.9995 * size:
            return f"{n / size:.1f}{letter}" if n < 9.95 * size else f"{n / size:.0f}{letter}"
    return str(int(n))


def spell_time(seconds):
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.1f} min"


def spent(got):
    """A run's effort in words, from summary() or a dict with the same keys: dollars when it cost any, tokens, time.
    "$0.03, read 1.2M tokens (1.1M from cache), wrote 45k, 12.4 min (8.1 min waiting for the model)"."""
    out, t = [], got.get("tokens")
    if got.get("cost_usd"):
        out.append(f"${got['cost_usd']:.2f}" if got["cost_usd"] >= 0.01 else f"${got['cost_usd']:.4f}")
    if t:
        out.append(f"read {short(t['read'])} tokens" + (f" ({short(t['cached'])} from cache)" if t["cached"] else "") + f", wrote {short(t['written'])}")
    if got.get("seconds"):
        model = got.get("model_seconds")
        out.append(spell_time(got["seconds"]) + (f" ({spell_time(model)} waiting for the model)" if model else ""))
    return ", ".join(out) or "no figures"


def _seconds(end, key):
    return round(end[key] / 1000, 1) if end.get(key) else None


def summary(events, server=None):
    """What a run came to, from its events (any source): model, session, whether the server was there, turns,
    cost, tokens, time and the error, if any (no result at all counts as an error). spent() puts the effort in words."""
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    end = next((e for e in reversed(events) if e.get("type") == "result"), {})
    status = next((s.get("status") for s in init.get("mcp_servers") or [] if s.get("name") == server), "missing") if server else None
    return {"model": init.get("model"), "session_id": end.get("session_id") or init.get("session_id"),
            "server_status": status, "turns": end.get("num_turns"), "cost_usd": end.get("total_cost_usd"),
            "tokens": tokens(end.get("usage")), "seconds": _seconds(end, "duration_ms"), "model_seconds": _seconds(end, "duration_api_ms"),
            "error": (end.get("result") or "unknown error") if end.get("is_error") else (None if end else "no result"),
            "result": end.get("result") if end and not end.get("is_error") else None, "end": end}
