"""Tools defined once, served anywhere: as MCP tools, OpenAI-style function tools (llama.cpp, LM Studio) or
Anthropic API tools.

    tools = Registry("house", instructions="...")

    @tools.tool()
    def wait(seconds: float = 5) -> str:
        "Let time pass ..."

    tools.add("render", "Render the scene.", {"type": "object", ...}, lambda args: ...)   # from a JSON schema
    tools.add_openai(openai_style_list, lambda name, args: ...)                          # from function-tool dicts

The decorator returns the function unchanged, so code and tests can still call it directly.
"""
import base64
import inspect
import io
import json
import mimetypes
import threading
import time
import typing
from datetime import datetime
from pathlib import Path

from .schema import check_object, converter_for, did_you_mean, function_schema


class ToolError(Exception):
    """Raise inside a tool for a problem the model should read and can fix: its text becomes the reply, marked as an error."""


class Result:
    """What a tool hands back: text, pictures (file paths, bytes or ready MCP image blocks) and whether it failed.
    structured: optional JSON-able data, sent as structuredContent next to the text."""
    __slots__ = ("text", "images", "is_error", "structured")

    def __init__(self, text="", images=(), is_error=False, structured=None):
        self.text, self.images, self.is_error, self.structured = str(text), list(images or ()), bool(is_error), structured

    def __repr__(self):
        return f"Result({self.text[:60]!r}, images={len(self.images)}, is_error={self.is_error})"


def as_result(value):
    """A tool's return value as a Result: str, Result, (text, images) or anything JSON-able."""
    if isinstance(value, Result):
        return value
    if value is None:
        return Result("")
    if isinstance(value, str):
        return Result(value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], (list, tuple)):
        return Result(value[0], value[1])
    return Result(json.dumps(value, indent=1, default=str), structured=value if isinstance(value, dict) else None)


def clip(text, limit, how="middle"):
    """Text cut to about limit characters, saying how much was cut. how: middle (keep both ends) or end."""
    text = str(text)
    if not limit or len(text) <= limit:
        return text
    cut = len(text) - limit
    if how == "end":
        return text[:limit] + f"\n... [{cut} characters cut]"
    return text[: limit // 2] + f"\n... [{cut} characters cut] ...\n" + text[-limit // 2:]


def image_block(img, max_side=None):
    """An MCP image block from a file path, bytes or a ready block. With max_side (needs Pillow) the picture is
    shrunk to fit and sent as PNG; otherwise the file's own bytes and type are sent."""
    if isinstance(img, dict):
        return img
    if max_side:
        from PIL import Image
        im = Image.open(io.BytesIO(img) if isinstance(img, (bytes, bytearray)) else img).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        data, mime = buf.getvalue(), "image/png"
    elif isinstance(img, (bytes, bytearray)):
        data, mime = bytes(img), "image/png"
    else:
        data = Path(img).read_bytes()
        mime = mimetypes.guess_type(str(img))[0] or "image/png"
    return {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": mime}


class Tool:
    def __init__(self, name, description, schema, run, annotations=None, validate=True):
        self.name, self.description, self.schema = name, description or "", schema or {"type": "object", "properties": {}}
        self.run, self.annotations, self.validate = run, annotations, validate

    def mcp(self):
        out = {"name": self.name, "description": self.description, "inputSchema": self.schema}
        if self.annotations:
            out["annotations"] = self.annotations
        return out

    def openai(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.schema}}

    def anthropic(self):
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


class Registry:
    """The tools of one server. validate: check arguments against the schema before a tool runs (unknown names
    with close names, missing ones, wrong types), for tools whose own setting doesn't say otherwise."""

    def __init__(self, name, version="1", instructions=None, validate=True):
        self.name, self.version, self.instructions, self.validate = name, version, instructions, validate
        self._tools = {}

    # ----- defining tools -----
    def tool(self, fn=None, *, name=None, description=None, annotations=None, validate=None):
        """Decorator: a tool from a function's signature, type hints and docstring."""
        def add(f):
            sig = inspect.signature(f)
            hints = typing.get_type_hints(f, include_extras=True)
            convs = {k: c for k in sig.parameters if (c := converter_for(hints.get(k, sig.parameters[k].annotation))) is not None}

            rest = next((k for k, p in sig.parameters.items() if p.kind is p.VAR_KEYWORD), None)   # **rest takes any other name
            rest_conv = convs.pop(rest, None)

            def run(args, f=f, convs=convs):
                def value(k, v):
                    conv = convs.get(k) if k in sig.parameters and k != rest else rest_conv
                    return conv(v) if conv and v is not None else v
                return f(**{k: value(k, v) for k, v in args.items()})
            schema = function_schema(f)
            schema.setdefault("additionalProperties", False)   # without **rest a Python function can't take names it doesn't list
            self._tools[name or f.__name__] = Tool(name or f.__name__, inspect.cleandoc(description or f.__doc__ or ""),
                                                   schema, run, annotations, self.validate if validate is None else validate)
            return f
        return add(fn) if fn is not None else add

    def add(self, name, description, schema, run, annotations=None, validate=None):
        """A tool from a JSON schema; run(args) does the work."""
        self._tools[name] = Tool(name, description, schema, run, annotations, self.validate if validate is None else validate)

    def add_openai(self, tools, run, annotations=None, validate=None):
        """Tools from OpenAI-style function dicts (what llama.cpp gets); run(name, args) does the work for all of them."""
        for t in tools:
            f = t.get("function", t)
            self.add(f["name"], f.get("description", ""), f.get("parameters") or {"type": "object", "properties": {}},
                     lambda args, n=f["name"]: run(n, args), (annotations or {}).get(f["name"]), validate)

    def remove(self, *names):
        for n in names:
            self._tools.pop(n, None)

    def clear(self):
        self._tools.clear()

    # ----- reading them -----
    def __contains__(self, name):
        return name in self._tools

    def __getitem__(self, name):
        return self._tools[name]

    def names(self):
        return list(self._tools)

    def mcp_tools(self):
        return [t.mcp() for t in self._tools.values()]

    def openai_tools(self):
        return [t.openai() for t in self._tools.values()]

    def anthropic_tools(self):
        return [t.anthropic() for t in self._tools.values()]

    # ----- calling -----
    def call(self, name, args=None):
        """Run one tool. Unknown tools, bad arguments and ToolError come back as error Results; other exceptions
        are raised for the caller (the server) to report."""
        args = args or {}
        tool = self._tools.get(name)
        if tool is None:
            return Result(f"No tool called {name}." + did_you_mean(name, self._tools), is_error=True)
        if not isinstance(args, dict):
            return Result(f"{name}: the arguments must be an object, not {type(args).__name__}.", is_error=True)
        if tool.validate:
            args, problems = check_object(args, tool.schema)
            if problems:
                text = f"Not done: {name} got " + ("bad arguments: " if len(problems) > 1 else "a bad argument: ") + "; ".join(problems)
                return Result(text if text[-1] in ".?!" else text + ".", is_error=True)
        try:
            return as_result(tool.run(args))
        except ToolError as e:
            return Result(str(e), is_error=True)

    def run(self, transport="stdio", **options):
        """Serve these tools (only stdio for now). Options go to StdioServer."""
        if transport != "stdio":
            raise ValueError(f"unknown transport {transport!r}; only stdio is built")
        from .server import StdioServer
        StdioServer(self, **options).serve()


class Pins:
    """Notices put in front of every reply until the model acknowledges them, e.g. a failure found by a check.
    set() a notice under a key; prefix() gives the text to put first; ack() takes keys away. A notice that goes
    away by itself (clear) and comes back is news again."""

    def __init__(self, heading="ATTENTION, until you acknowledge it: ", footer=" Use acknowledge once you have taken it into account."):
        self.heading, self.footer = heading, footer
        self._now, self._acked, self._lock = {}, set(), threading.Lock()

    def set(self, key, text):
        with self._lock:
            self._now[key] = text

    def clear(self, key):
        with self._lock:
            self._now.pop(key, None)
            self._acked.discard(key)

    def sync(self, current):
        """Replace all notices by current ({key: text}); keys that went away are no longer acknowledged."""
        with self._lock:
            self._now = dict(current)
            self._acked &= set(current)

    def ack(self, keys="all"):
        """Acknowledge keys ("all" or a list); returns the keys that were not pinned."""
        with self._lock:
            keys = set(self._now) if keys == "all" else set(keys)
            self._acked |= keys & set(self._now)
            return sorted(keys - set(self._now))

    def open(self):
        with self._lock:
            return {k: v for k, v in self._now.items() if k not in self._acked}

    def prefix(self):
        new = self.open()
        return (self.heading + "; ".join(new.values()) + "." + self.footer + "\n") if new else ""


class CallLog:
    """One JSON line per tool call: wall clock, tool, arguments, seconds it took, and how long the model took
    since the previous reply (the gap: time the world ran on without a new instruction)."""

    def __init__(self, path, clip_args=400, clip_result=400):
        self.path, self.clip_args, self.clip_result = Path(path), clip_args, clip_result
        self.last_reply, self.gaps, self.calls, self._lock = None, [], 0, threading.Lock()

    def write(self, tool, args=None, result=None, seconds=None, **more):
        with self._lock:
            now = time.perf_counter()
            gap = None if self.last_reply is None or seconds is None else round(now - seconds - self.last_reply, 2)
            if gap is not None:
                self.gaps.append(gap)
            self.calls += 1
            rec = {"clock": datetime.now().isoformat(timespec="milliseconds"), "tool": tool,
                   "seconds_since_last_reply": gap,
                   **({"args": clip(json.dumps(args, default=str), self.clip_args)} if args is not None else {}),
                   **({"result": clip(result.text, self.clip_result), "is_error": result.is_error, "pictures": len(result.images)}
                      if isinstance(result, Result) else {}),
                   **({"seconds": round(seconds, 2)} if seconds is not None else {}), **more}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self.last_reply = now

    def summary(self):
        g = self.gaps
        return {"tool_calls": self.calls, "longest_time_between_calls_s": max(g, default=None),
                "average_time_between_calls_s": round(sum(g) / len(g), 2) if g else None}
