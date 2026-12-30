"""An agent loop for a local model (llama.cpp's llama-server, LM Studio, any OpenAI-compatible chat API) that uses
the tools of an MCP server, and writes the run as the common event format (events.py), like Claude Code does.

    loop = LocalLoop(url="http://127.0.0.1:8190/v1", model="my-model", server=[python, "house.py"], server_name="house",
                     system="You are ...", prompt="Start ...", done=lambda text: "ALL DONE" in text)
    loop.run()          # events go to stdout (or Writer(...) given as events=)

What it does each turn: keep the conversation small (context.py's rules), send it (model.py's call: tries, room left,
thinking switch, speed figures), show what the model said, run the tools it called (MCP tools through the server,
local tools through their own handler) and add the results. Pictures in tool results go to the model as a user
message right after the results (tool messages carry text only).

Keeping the conversation small, each switched on by its setting:
- keep_images: only the newest pictures stay;
- read_only: tools whose repeated identical results fold to one line;
- fold_at: old tool results fold into a running log written by a summary call;
- compact_at: when the prompt passes this share of the context, the model writes a summary of its work and the
  conversation restarts from its start, the summary and the last keep_tail messages;
- without compact_at, trim_at (tokens) keeps the first keep_head and last keep_tail messages (the old way);
- prepare(loop): the caller's own rules, run before each call.
"""
import json
import time

from . import context as ctx
from .client import StdioClient
from .events import Totals, Writer, cached_tokens, tool_use, usage
from .model import Model, ModelError, post, thinking_switch, timings   # noqa: F401  (ModelError, thinking_switch: kept importable from here)


def openai_tools(mcp_tools):
    """MCP tool dicts -> OpenAI function tools."""
    out = []
    for t in mcp_tools:
        schema = dict(t.get("inputSchema") or {"type": "object", "properties": {}})
        schema.setdefault("type", "object")
        out.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "", "parameters": schema}})
    return out


def chat(url, body, timeout=180):
    """One OpenAI-compatible /chat/completions call; the parsed reply."""
    return post(url, body, timeout)


def trim(messages, keep_head=4, keep_tail=14):
    """Keep the first keep_head messages (system, task, first results) and the last keep_tail, never starting the tail
    with a tool result whose call was cut away."""
    n = start_of(messages, keep_head)
    if len(messages) <= keep_tail + n:
        return messages
    return messages[:n] + tail(messages, keep_tail)


def start_of(messages, n):
    """n, moved past the tool results that belong to the last call in messages[:n] (a call must keep all its results)."""
    while n < len(messages) and messages[n].get("role") == "tool":
        n += 1
    return n


def arguments(raw):
    """(arguments, problem): a call's JSON arguments as a dict; raw line breaks inside strings are allowed."""
    try:
        args = json.loads(raw or "{}", strict=False) if isinstance(raw, str) or raw is None else raw
    except ValueError as exc:
        return {}, f"the arguments are not valid JSON ({exc})"
    return (args, None) if isinstance(args, dict) else ({}, f"the arguments must be an object, not {type(args).__name__}")


def tail(messages, n):
    """The last n messages, not starting with a tool result whose call was cut away."""
    t = messages[-n:] if n else []
    while t and t[0].get("role") == "tool":
        t = t[1:]
    return t


SUMMARY_NOTE = "Summary of your earlier work (written by you):\n"


class LocalTool:
    """A tool the loop answers itself (not the server's): handler(args, loop) -> text."""

    def __init__(self, name, description, parameters, handler):
        self.name, self.handler = name, handler
        self.spec = {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


class LocalLoop:
    def __init__(self, *, url, model, server, server_name, system, prompt, env=None, cwd=None, events=None,
                 local_tools=(), done=None, nudge=None, debrief=None, thinking=False, thinking_how="template",
                 max_turns=250, trim_at=24000, keep_head=4, keep_tail=14, debrief_tail=18, context=None,
                 max_tokens=1536, temperature=0.4, sampling=None, call_timeout=180, tool_timeout=900, tries=3, retry_wait=2,
                 keep_images=None, read_only=(), fold_at=None, keep_share=0.20, compact_at=None, summary_tokens=700,
                 compact_prompt=ctx.COMPACT_PROMPT, give_up_after=None, prepare=None, before_call=None, model_log=None):
        self.url, self.model, self.server, self.server_name = url, model, list(server), server_name
        self.system, self.prompt, self.env, self.cwd = system, prompt, env, cwd
        self.events = events or Writer()
        self.local = {t.name: t for t in local_tools}
        self.done, self.nudge, self.debrief = done or (lambda text: False), nudge, debrief
        self.thinking, self.thinking_how = thinking, thinking_how
        self.max_turns, self.trim_at, self.keep_head, self.keep_tail, self.debrief_tail = max_turns, trim_at, keep_head, keep_tail, debrief_tail
        self.context, self.max_tokens, self.temperature, self.sampling = context, max_tokens, temperature, dict(sampling or {})
        self.call_timeout, self.tool_timeout, self.tries, self.retry_wait = call_timeout, tool_timeout, tries, retry_wait
        self.messages, self.turns, self.last_text, self.over, self.prompt_tokens = [], 0, "", False, 0
        self.keep_images, self.read_only, self.fold_at, self.keep_share = keep_images, tuple(read_only), fold_at, keep_share
        self.compact_at, self.summary_tokens, self.compact_prompt = compact_at, summary_tokens, compact_prompt
        self.give_up_after, self.prepare, self.model_log, self.quiet, self.compactions = give_up_after, prepare, model_log, 0, 0
        self.totals, self.started, self.waited = Totals(), None, 0.0   # waited: seconds the last reply took
        self.next_compact, self.sent, self.lost_server = 0, 0, None   # sent: how many messages the last call held
        self.model_call = Model(url=url, model=model, context=context, max_tokens=max_tokens, temperature=temperature,
                                sampling=lambda role: self.sampling, think=lambda role: self.thinking, think_how=thinking_how,
                                timeout=call_timeout, tries=tries, retry_wait=retry_wait, before_call=before_call,
                                post=lambda body: chat(self.url, body, self.call_timeout))

    # ----- the model -----
    def body(self, messages, tools):
        return self.model_call.body(messages, tools)

    def ask(self, messages, tools, max_tokens=None, thinking=None):
        """The whole reply of one call (tries and all); raises ModelError."""
        keep = self.thinking
        if thinking is not None:
            self.thinking = thinking
        t0, used = time.time(), None
        try:
            _, used, resp = self.model_call.call(messages, tools, max_tokens=max_tokens, log=self.model_log)
            return resp
        finally:
            self.thinking, self.waited = keep, time.time() - t0
            self.totals.add(used, self.waited)

    def text_of(self, resp):
        return (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

    # ----- keeping the conversation small -----
    def tidy(self):
        """The context rules, before each call."""
        if self.keep_images:
            ctx.prune_images(self.messages, self.keep_images)
        if self.read_only:
            ctx.prune_repeats(self.messages, self.read_only)
        if self.fold_at and self.context:
            try:
                got = ctx.fold_old(self.messages, self.summarize, self.context, self.fold_at, self.keep_share,
                                   estimate=self.model_call.estimate_tokens)
            except ModelError:
                got = None
            if got:
                self.messages = got[0]
                self.events.compacted()
        if self.prepare:
            self.prepare(self)

    def summarize(self, prev, lines):
        resp = self.ask(ctx.summary_request(prev, lines, self.prompt), None, max_tokens=self.summary_tokens, thinking=False)
        return self.text_of(resp)

    def compact(self):
        """The model writes a summary of its work; the conversation restarts from its start (keep_head messages),
        the summary and the last keep_tail messages. Without compact_at: the old trim."""
        if not self.compact_at:
            self.messages = trim(self.messages, self.keep_head, self.keep_tail)
            self.events.compacted()
            return
        try:
            resp = self.ask(ctx.settled(self.messages) + [{"role": "user", "content": self.compact_prompt}], None,
                            max_tokens=self.summary_tokens, thinking=False)
            summary = self.text_of(resp)
        except ModelError:
            summary = ""
        start = start_of(self.messages, self.keep_head)
        head, rest = self.messages[:start], self.messages[start:]
        note = [{"role": "user", "content": SUMMARY_NOTE + summary}] if summary else []
        old = [m for m in rest if isinstance(m.get("content"), str) and m["content"].startswith(SUMMARY_NOTE)]
        rest = [m for m in rest if m not in old]   # the new summary covers the old one; without a new one the old stays
        note = note or old[-1:]
        limit = self.compact_at * self.context
        est = self.model_call.estimate_tokens
        ratio = min(3.0, max(0.5, self.prompt_tokens / max(1, est(self.messages[:self.sent]))))   # the model's tokens per estimated token
        n = self.keep_tail   # fewer recent messages when the kept part would still be near the limit
        while n > 2 and ratio * est(head + note + tail(rest, n)) > 0.6 * limit:
            n -= 2
        self.messages = head + note + tail(rest, n)
        self.next_compact = float("inf")   # set from the next call's real prompt size: the start alone may be big
        self.compactions += 1
        self.events.compacted(trigger="auto", pre_tokens=self.prompt_tokens, kept_messages=n, summary=summary)

    def too_long(self):
        if self.compact_at and self.context:   # what the last call held, plus what came since (a long result counts at once)
            size = self.prompt_tokens + self.model_call.estimate_tokens(self.messages[self.sent:])
            return size > max(self.compact_at * self.context, self.next_compact)
        return self.prompt_tokens > self.trim_at

    # ----- tools -----
    def call_tool(self, client, name, args):
        """(text, images [(mime, base64)], is_error)."""
        if name in self.local:
            try:
                return str(self.local[name].handler(args, self)), [], False
            except Exception as exc:
                return f"Error: {name} failed ({type(exc).__name__}: {exc})", [], True
        try:
            res = client.call(name, args, timeout=self.tool_timeout)
        except Exception as exc:
            if not client.alive():
                self.lost_server = str(exc)
            return f"Error calling {name}: {exc}", [], True
        content = res.get("content") or []
        text = "\n".join(c.get("text", "") if c.get("type") == "text" else str(c) for c in content if c.get("type") != "image")
        images = [(c.get("mimeType", "image/png"), c.get("data", "")) for c in content if c.get("type") == "image"]
        return text, images, bool(res.get("isError"))

    def prefixed(self, name):
        return f"mcp__{self.server_name}__{name}"

    # ----- the loop -----
    def run(self):
        """Runs the whole session; returns the result event."""
        self.started = time.time()
        with StdioClient(self.server, env=self.env, cwd=self.cwd, timeout=self.tool_timeout, name="mcpkit-local-loop") as client:
            tools = openai_tools(client.tools()) + [t.spec for t in self.local.values()]
            self.events.init(self.model, servers={self.server_name: "connected"})
            self.messages = [{"role": "system", "content": self.system}, {"role": "user", "content": self.prompt}]
            for self.turns in range(1, self.max_turns + 1):
                self.tidy()
                self.sent = len(self.messages)
                try:
                    resp = self.ask(self.messages, tools)
                except ModelError as exc:
                    return self.end(f"local LLM error: {exc}", is_error=True)
                if not self.step(client, resp):
                    break
                if self.lost_server:
                    return self.end(f"the tool server stopped: {self.lost_server}"[:1500], is_error=True)
            return self.finish()

    def step(self, client, resp):
        """One reply: show it, run its tool calls. False when the session should end."""
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        u = resp.get("usage") or {}
        self.prompt_tokens = u.get("prompt_tokens") or 0
        if self.next_compact == float("inf") and self.prompt_tokens:   # first call after a compaction: no new one until it has grown
            self.next_compact = 1.25 * self.prompt_tokens
            if self.context:   # but always before the context is full
                self.next_compact = min(self.next_compact, 0.9 * self.context)
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        calls = msg.get("tool_calls") or []
        shown = content or (f"[thinking] {reasoning[:400]}" if reasoning else "")
        if content:
            self.last_text = content
        parsed, kept = [], []
        for k, c in enumerate(calls):
            fn = c.get("function") or {}
            args, problem = arguments(fn.get("arguments"))
            cid, name = c.get("id") or f"call_{self.turns}_{k}", fn.get("name") or ""
            parsed.append((cid, name, args, problem))
            # Kept with an id, so the results can name their call (model.valid_calls sees to bad JSON when it is sent).
            raw = fn.get("arguments")
            kept.append({"id": cid, "type": "function", "function": {"name": name, "arguments": raw if raw and isinstance(raw, str) else json.dumps(args)}})
        tm = timings(resp)
        extra = {"seconds": round(self.waited, 1), **({"timings": tm} if tm else {})}
        cached = cached_tokens(u)
        self.events.assistant(text=shown, tool_uses=[tool_use(i, self.prefixed(n), a) for i, n, a, _ in parsed],
                              usage=usage(self.prompt_tokens - cached, u.get("completion_tokens") or 0, cached), msg_id=f"local-{self.turns}", **extra)
        reply = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            reply["tool_calls"] = kept
        self.messages.append(reply)
        if not calls:
            self.quiet += 1
            if self.over or not self.nudge or (self.give_up_after and self.quiet >= self.give_up_after):
                return False
            self.messages.append({"role": "user", "content": self.nudge})
            return True
        self.quiet = 0
        results, pictures = [], []
        for call_id, name, args, problem in parsed:
            if problem:
                text, images, is_error = f"Not run: {problem}. Send the call again with a complete JSON object.", [], True
            else:
                text, images, is_error = self.call_tool(client, name, args)
            if self.done(text):
                self.over = True
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
            results.append((call_id, text, is_error))
            pictures += images
        self.events.tool_results(results)
        if pictures:
            self.messages.append({"role": "user", "content": [{"type": "text", "text": "The pictures from those results:"}]
                                  + [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for m, d in pictures]})
        if self.over:
            return False
        if self.too_long():
            self.compact()
        return True

    def effort(self):
        """The run so far, in the result event's fields (Claude Code's names)."""
        return {"usage": self.totals.usage(), "duration_ms": int(1000 * (time.time() - (self.started or time.time()))),
                "duration_api_ms": int(1000 * self.totals.seconds)}

    def end(self, text, **more):
        return self.events.result(text, turns=self.turns, cost_usd=0.0, **{**self.effort(), **more})

    def finish(self):
        more = self.effort()   # before the debrief: Claude's is a call of its own too, not part of the run
        if self.debrief:
            self.messages.append({"role": "user", "content": self.debrief})
            try:
                resp = self.ask(trim(self.messages, self.keep_head, self.debrief_tail), None)
                more["debrief"] = self.text_of(resp)
            except ModelError as exc:
                more["debrief"] = f"(no debrief: {exc})"
        return self.end(self.last_text, **more)
