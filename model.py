"""One call to a local model through an OpenAI-compatible chat API (llama.cpp's llama-server, LM Studio, others),
with what long runs showed is needed.

    m = Model(url="http://127.0.0.1:8190/v1", model="my-model", context=32768)
    msg, usage, data = m.call(messages, tools, role="worker", log=print_log)

What it does:
- max_tokens never asks for more than the context has left (an estimate of the prompt, less a margin);
- thinking on or off per role: llama-server takes the chat template's enable_thinking, LM Studio honours only
  reasoning_effort "none" (tested 2026-12-22);
- sampling settings per role;
- 3 tries; after_fail(attempt) runs after each failure (such as reloading the model);
- every call is logged: llm_call (seconds, usage, finish, llama-server's speed figures), llm_error per failed try,
  llm_cut_off when the reply ran into max_tokens (with how repetitive its end is: a loop compresses far better than prose);
- hooks: before_call() (such as starting llama-server when it went away) and
  after_call(log) (such as a check that the model has not spilled out of GPU memory).
Standard library only; post= replaces the HTTP call (to go through requests, say).
"""
import http.client
import json
import time
import urllib.error
import urllib.request
import zlib


class ModelError(RuntimeError):
    pass


def post(url, body, timeout=600):
    """One /chat/completions call; the parsed reply. A non-200 answer raises ModelError with its text."""
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ModelError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from None


def estimate_tokens(messages, tools=None, chars_per_token=3.3, image_tokens=800):
    """A quick count before the call: characters / chars_per_token, plus image_tokens per picture."""
    chars, imgs = 0, 0
    for m in messages:
        c = m.get("content") or ""
        if isinstance(c, str):
            chars += len(c)
        else:
            for part in c:
                if part.get("type") == "text":
                    chars += len(part["text"])
                else:
                    imgs += 1
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / chars_per_token) + imgs * image_tokens


def room(messages, tools, max_tokens, context, margin=0.02, least=64, **estimate):
    """max_tokens kept within what the context has left after the prompt (less margin * context)."""
    left = context - estimate_tokens(messages, tools, **estimate) - int(margin * context)
    return max(least, min(max_tokens, left))


def valid_calls(messages):
    """The messages with every tool call's arguments as strict JSON. Models send cut-off JSON or raw line breaks inside
    strings; a server that reads the arguments back for its chat template can refuse the whole conversation over it, on
    every later call. Text that is no JSON at all is wrapped, so the model still sees what it sent. Nothing is changed
    in place, and the same list comes back when all is well."""
    out = None
    for i, m in enumerate(messages):
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        fixed = None
        for k, c in enumerate(calls or []):
            raw = (c.get("function") or {}).get("arguments")
            if not isinstance(raw, str):
                continue
            try:
                json.loads(raw)
                continue
            except ValueError:
                pass
            try:
                good = json.dumps(json.loads(raw, strict=False))
            except ValueError:
                good = json.dumps({"not_valid_json": raw}) if raw.strip() else "{}"
            fixed = fixed or list(calls)
            fixed[k] = {**c, "function": {**c["function"], "arguments": good}}
        if fixed:
            out = out or list(messages)
            out[i] = {**m, "tool_calls": fixed}
    return out or messages


def thinking_switch(on, how="template"):
    """The body fields that turn thinking on or off. how: "template" (llama-server's chat_template_kwargs),
    "effort" (LM Studio: only reasoning_effort "none" works), anything else: none."""
    if how == "template":
        return {"chat_template_kwargs": {"enable_thinking": bool(on)}}
    if how == "effort":
        return {} if on else {"reasoning_effort": "none"}
    return {}


def reply_of(data):
    """The first choice of a reply; ModelError when it has none (an error body, an empty list)."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict) or not isinstance(choices[0].get("message"), dict):
        raise ModelError(f"the reply has no message: {str(data)[:300]}")
    return choices[0]


def timings(data):
    """llama-server's speed figures from a reply: generation and prompt tokens per second, tokens reused from the cache."""
    tm = data.get("timings") or {}
    if not tm:
        return {}
    return {"gen_tps": round(tm.get("predicted_per_second", 0), 1), "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
            "cached": tm.get("cache_n")}


def cut_off_record(msg):
    """What to log about a reply that ran into max_tokens: its whole text, and repeat_ratio, how well the last 20k
    characters compress (looping text ~0.1, prose ~0.35+), to tell a loop from overthinking."""
    thinking = msg.get("reasoning_content") or ""
    answer = msg.get("content") or ""
    calls = json.dumps(msg.get("tool_calls"), ensure_ascii=False) if msg.get("tool_calls") else ""
    tail = (thinking + answer + calls).encode("utf-8", "replace")[-20000:]
    return {"repeat_ratio": round(len(zlib.compress(tail)) / max(1, len(tail)), 3), "thinking_chars": len(thinking),
            "answer_chars": len(answer), "thinking": thinking, "answer": answer, "tool_calls": calls}


class Model:
    """A local model's settings and its call. Every setting can be a plain value; sampling and think can also be
    a function of the role (sampling(role) -> dict, think(role) -> True/False/None, None meaning: send no switch)."""

    def __init__(self, *, url=None, model, context=None, max_tokens=1536, margin=0.02, chars_per_token=3.3, image_tokens=800,
                 sampling=None, think=None, think_how="template", think_explicit=True, temperature=None,
                 timeout=600, tries=3, retry_wait=0.0, retry_on=(OSError, ValueError, KeyError, ModelError, http.client.HTTPException),
                 post=None, before_call=None, after_call=None, after_fail=None):
        self.url, self.model, self.context, self.max_tokens, self.margin = url, model, context, max_tokens, margin
        self.estimate = {"chars_per_token": chars_per_token, "image_tokens": image_tokens}
        self.sampling, self.think, self.think_how, self.think_explicit = sampling, think, think_how, think_explicit
        self.temperature, self.timeout, self.tries, self.retry_wait, self.retry_on = temperature, timeout, tries, retry_wait, tuple(retry_on)
        self._post, self.before_call, self.after_call, self.after_fail = post, before_call, after_call, after_fail

    def estimate_tokens(self, messages, tools=None):
        return estimate_tokens(messages, tools, **self.estimate)

    def room(self, messages, tools=None, max_tokens=None):
        want = max_tokens or self.max_tokens
        return room(messages, tools, want, self.context, self.margin, **self.estimate) if self.context else want

    def _role(self, value, role):
        return value(role) if callable(value) else value

    def body(self, messages, tools=None, max_tokens=None, temperature=None, role=None):
        b = {"model": self.model, "messages": valid_calls(messages), "max_tokens": self.room(messages, tools, max_tokens)}
        if self.temperature is not None:
            b["temperature"] = self.temperature
        b.update(self._role(self.sampling, role) or {})
        if temperature is not None:
            b["temperature"] = temperature
        think = self._role(self.think, role)
        if think is False or (think is not None and self.think_explicit):
            b.update(thinking_switch(think, self.think_how))
        if tools:
            b["tools"] = tools
            b["tool_choice"] = "auto"
        return b

    def post(self, body):
        return self._post(body) if self._post else post(self.url, body, self.timeout)

    def call(self, messages, tools=None, max_tokens=None, temperature=None, role=None, log=None):
        """(message, usage, whole reply). Raises ModelError after the last failed try."""
        if self.before_call:
            self.before_call()
        body = self.body(messages, tools, max_tokens, temperature, role)
        last = None
        for attempt in range(self.tries):
            try:
                t0 = time.time()
                data = self.post(body)
                choice = reply_of(data)
            except self.retry_on as exc:
                last = exc
                if log:
                    log("llm_error", attempt=attempt + 1, error=str(exc)[:300])
                if self.after_fail:
                    self.after_fail(attempt)
                if self.retry_wait and attempt + 1 < self.tries:
                    time.sleep(self.retry_wait * (attempt + 1))
                continue
            # The reply is in: nothing below may throw it away or ask again.
            msg, usage = choice["message"], data.get("usage") or {}
            if log:
                log("llm_call", seconds=round(time.time() - t0, 1), usage=usage, finish=choice.get("finish_reason"), **timings(data))
                if self.after_call:
                    try:
                        self.after_call(log)
                    except Exception as exc:
                        log("after_call_failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
                if choice.get("finish_reason") == "length":
                    log("llm_cut_off", **cut_off_record(msg))
            return msg, usage, data
        raise ModelError(f"model failed {self.tries} times: {last}")
