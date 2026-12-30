"""JSON schemas from Python type hints, and checking a model's arguments against a schema.

Standard library only. Covers what tool arguments need: str, int, float, bool, None, Optional / unions,
list[X], dict[str, X], Literal, TypedDict, dataclasses, Annotated[X, "description"], and pydantic-style models
(anything with model_json_schema / model_validate), without importing pydantic.
"""
import dataclasses
import difflib
import inspect
import json
import types
import typing

EMPTY = inspect.Parameter.empty
_NONE = type(None)


def close_names(name, pool, n=3, cutoff=0.6):
    """Names in pool that look like name, closest first ("did you mean ...?")."""
    return difflib.get_close_matches(str(name), [str(p) for p in pool], n=n, cutoff=cutoff)


def did_you_mean(name, pool):
    close = close_names(name, pool)
    return f" Did you mean {' or '.join(close)}?" if close else ""


def _is_typeddict(t):
    return isinstance(t, type) and issubclass(t, dict) and hasattr(t, "__annotations__") and hasattr(t, "__total__")


def _is_model(t):
    return isinstance(t, type) and hasattr(t, "model_json_schema") and hasattr(t, "model_validate")


def _again(names):
    """The schema of an object inside another of its own kind (a tree's branches). Written out it would never end."""
    return {"type": "object", **({"description": f"again an object with: {', '.join(names)}"} if names else {})}


def _inline_refs(schema):
    """Replace $ref/$defs (pydantic's output) by the definitions themselves, and drop titles: models read plain trees best.
    What stands next to a $ref (a description, a default) is kept."""
    defs = schema.get("$defs") or schema.get("definitions") or {}

    def walk(x, inside=()):
        if isinstance(x, list):
            return [walk(v, inside) for v in x]
        if not isinstance(x, dict):
            return x
        if "$ref" in x:
            name = x["$ref"].rsplit("/", 1)[-1]
            d, beside = defs[name], walk({k: v for k, v in x.items() if k != "$ref"}, inside)
            if name not in inside:
                return {**walk(d, inside + (name,)), **beside}
            return {**(_again(d["properties"]) if d.get("properties") else {k: d[k] for k in ("type",) if k in d}), **beside}
        out = {}
        for k, v in x.items():
            if k == "properties":   # names of fields, which may be called "title" too
                out[k] = {n: walk(p, inside) for n, p in v.items()}
            elif k in ("default", "const", "enum", "examples"):   # values, not schemas
                out[k] = v
            elif k not in ("$defs", "definitions", "title"):
                out[k] = walk(v, inside)
        return out
    return walk(schema)


def schema_for(t, inside=()):
    """The JSON schema for one type hint. inside: the dataclasses and TypedDicts it stands in (for ones that hold themselves)."""
    if t is EMPTY or t is typing.Any or t is object:
        return {}
    if t is None or t is _NONE:
        return {"type": "null"}
    origin, args = typing.get_origin(t), typing.get_args(t)
    if origin is typing.Annotated:
        out = dict(schema_for(args[0], inside))
        for extra in args[1:]:
            if isinstance(extra, str):
                out["description"] = extra
            elif isinstance(extra, dict):
                out.update(extra)
        return out
    if origin is typing.Union or (hasattr(types, "UnionType") and isinstance(t, types.UnionType)):
        return {"anyOf": [schema_for(a, inside) for a in args]}
    if origin is typing.Literal:
        out = {"enum": list(args)}
        kinds = {type(a) for a in args}
        if len(kinds) == 1:
            out["type"] = {str: "string", int: "integer", float: "number", bool: "boolean"}.get(kinds.pop())
            if out["type"] is None:
                del out["type"]
        return out
    if origin in (list, tuple, set, frozenset) or t in (list, tuple, set):
        out = {"type": "array"}
        if args:   # tuple[X, ...] and list[X] alike: items of the first type
            out["items"] = schema_for(args[0], inside)
        return out
    if origin is dict or t is dict:
        out = {"type": "object"}
        if len(args) == 2:
            out["additionalProperties"] = schema_for(args[1], inside)
        return out
    if t is bool:
        return {"type": "boolean"}
    if t is int:
        return {"type": "integer"}
    if t is float:
        return {"type": "number"}
    if t is str:
        return {"type": "string"}
    if _is_model(t):
        return _inline_refs(t.model_json_schema())
    if _is_typeddict(t):
        hints = typing.get_type_hints(t, include_extras=True)
        if t in inside:
            return _again(hints)
        required = getattr(t, "__required_keys__", set(hints) if t.__total__ else set())
        return {"type": "object", "properties": {k: schema_for(v, inside + (t,)) for k, v in hints.items()},
                **({"required": [k for k in hints if k in required]} if required else {}), "additionalProperties": False}
    if dataclasses.is_dataclass(t):
        hints = typing.get_type_hints(t, include_extras=True)
        fields = dataclasses.fields(t)
        if t in inside:
            return _again([f.name for f in fields])
        required = [f.name for f in fields if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        return {"type": "object", "properties": {f.name: schema_for(hints.get(f.name, EMPTY), inside + (t,)) for f in fields},
                **({"required": required} if required else {}), "additionalProperties": False}
    raise TypeError(f"no JSON schema for the type hint {t!r}")


def _json_default(v):
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def function_schema(fn, skip=()):
    """The arguments schema of a function, from its signature and type hints. Parameters named in skip are left out.
    **rest becomes additionalProperties: any other name, with a value of its type."""
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn, include_extras=True)
    props, required, rest = {}, [], None
    for name, p in sig.parameters.items():
        if name in skip or p.kind is p.VAR_POSITIONAL:
            continue
        if p.kind is p.VAR_KEYWORD:
            try:
                rest = schema_for(hints.get(name, p.annotation)) or True
            except TypeError:   # a hint with no schema (Unpack[...]): any value
                rest = True
            continue
        s = dict(schema_for(hints.get(name, p.annotation)))
        if p.default is EMPTY:
            required.append(name)
        elif _json_default(p.default):
            s["default"] = p.default
        props[name] = s
    out = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    if rest is not None:
        out["additionalProperties"] = rest
    return out


def converter_for(t):
    """A function that turns checked JSON into the type the tool asked for (models, dataclasses), or None if JSON is fine as it is."""
    origin, args = typing.get_origin(t), typing.get_args(t)
    if origin is typing.Annotated:
        return converter_for(args[0])
    if origin is typing.Union or (hasattr(types, "UnionType") and isinstance(t, types.UnionType)):
        inner = [(a, converter_for(a)) for a in args if a is not _NONE]
        if len(inner) == 1 and inner[0][1]:
            conv = inner[0][1]
            return lambda v: None if v is None else conv(v)
        return None
    if origin in (list, tuple, set, frozenset) and args:
        conv = converter_for(args[0])
        if conv:
            make = origin if origin is not tuple else tuple
            return lambda v: make(conv(x) for x in v)
        return None
    if origin is dict and len(args) == 2:
        conv = converter_for(args[1])
        return (lambda v: {k: conv(x) for k, x in v.items()}) if conv else None
    if _is_model(t):
        return t.model_validate
    if dataclasses.is_dataclass(t):
        def make_one(v):   # looks its fields up only now: a dataclass may hold itself
            hints = typing.get_type_hints(t)
            convs = {k: converter_for(hints[k]) for k in v if k in hints}
            return t(**{k: (convs[k](x) if convs.get(k) else x) for k, x in v.items()})
        return make_one
    return None


# ---------- checking arguments ----------

_TYPES = {"string": str, "boolean": bool, "object": dict, "array": list, "null": _NONE}


def _describe(s):
    if "enum" in s:
        return "one of " + ", ".join(json.dumps(v) for v in s["enum"])
    if "anyOf" in s:
        return " or ".join(_describe(x) for x in s["anyOf"])
    t = s.get("type")
    if isinstance(t, list):
        return " or ".join(t)
    return {"integer": "a whole number", "number": "a number", "string": "text", "boolean": "true or false",
            "object": "an object", "array": "a list", "null": "null"}.get(t, "any value")


def _coerce(value, s):
    """(converted value, problem or None) for one value against one schema. Lenient like pydantic's lax mode:
    "1.5" passes as a number, 3.0 as an integer, "true" as true."""
    if not s:
        return value, None
    if "anyOf" in s:
        first = None
        for option in s["anyOf"]:
            v, problem = _coerce(value, option)
            if problem is None:
                return v, None
            first = first or problem
        return value, f"should be {_describe(s)}"
    if "enum" in s and "type" not in s:
        if any(value == e and isinstance(value, bool) == isinstance(e, bool) for e in s["enum"]):   # in Python True == 1
            return value, None
        return value, f"should be {_describe(s)}" + did_you_mean(value, [str(e) for e in s["enum"]])
    t = s.get("type")
    if isinstance(t, list):
        return _coerce(value, {"anyOf": [{**s, "type": x} for x in t]})
    if t == "number":
        if isinstance(value, bool):
            return value, "should be a number, not true/false"
        if isinstance(value, (int, float)):
            pass
        elif isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                return value, f"should be a number, not {json.dumps(value)}"
        else:
            return value, f"should be a number, not {_kind(value)}"
    elif t == "integer":
        if isinstance(value, bool):
            return value, "should be a whole number, not true/false"
        if isinstance(value, float):
            if not value.is_integer():
                return value, f"should be a whole number, not {value}"
            value = int(value)
        elif isinstance(value, str):
            try:
                f = float(value.strip())
            except ValueError:
                return value, f"should be a whole number, not {json.dumps(value)}"
            if not f.is_integer():
                return value, f"should be a whole number, not {value}"
            value = int(f)
        elif not isinstance(value, int):
            return value, f"should be a whole number, not {_kind(value)}"
    elif t == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
        value = value.strip().lower() == "true"
    elif t in _TYPES and not isinstance(value, _TYPES[t]):
        if t == "array" and isinstance(value, tuple):
            value = list(value)
        else:
            return value, f"should be {_describe(s)}, not {_kind(value)}"
    if "enum" in s and value not in s["enum"]:
        return value, f"should be {_describe(s)}" + did_you_mean(value, [str(e) for e in s["enum"]])
    for key, cmp, word in (("minimum", lambda a, b: a < b, "at least"), ("maximum", lambda a, b: a > b, "at most")):
        if key in s and isinstance(value, (int, float)) and cmp(value, s[key]):
            return value, f"should be {word} {s[key]}"
    if t == "array" and "items" in s:
        out = []
        for i, item in enumerate(value):
            v, problem = _coerce(item, s["items"])
            if problem:
                return value, f"item {i}: {problem}"
            out.append(v)
        value = out
    elif t == "object" and isinstance(value, dict):
        value, problems = check_object(value, s)
        if problems:
            return value, "; ".join(problems)
    return value, None


def _kind(v):
    return {str: "text", bool: "true/false", int: "a number", float: "a number", dict: "an object", list: "a list",
            _NONE: "null"}.get(type(v), type(v).__name__)


def check_object(args, s, where=""):
    """(converted args, [problems]) for an object against an object schema: unknown names (with close names, or the
    argument they belong inside), missing required ones, and each value's type."""
    props = s.get("properties") or {}
    extra = s.get("additionalProperties", True)
    out, problems = {}, []
    stray = {n: v for n, v in args.items() if n not in props and not close_names(n, props)} if extra is False else {}
    home = _belong_inside(stray, props, args)
    if stray:
        problems.append(f"{', '.join(where + n for n in stray)}: there is no such argument." + (
            f" Put {'them' if len(stray) > 1 else 'it'} inside {home}: {home}={json.dumps({**(args.get(home) or {}), **stray})}" if home
            else f" Arguments are: {', '.join(props)}" if props else ""))
    for name, value in args.items():
        label = f"{where}{name}"
        if name in props:
            v, problem = _coerce(value, props[name])
        elif extra is False:
            if name not in stray:
                problems.append(f"{label}: there is no such argument." + did_you_mean(name, props))
            continue
        elif isinstance(extra, dict):
            v, problem = _coerce(value, extra)
        else:
            v, problem = value, None
        if problem:
            problems.append(f"{label} {problem}")
        out[name] = v
    for name in s.get("required") or []:
        if name not in args and name != home:
            problems.append(f"{where}{name} is missing (it is required)")
    return out, problems


def _belong_inside(stray, props, args):
    """The one argument that takes any names and could hold these values too, or None: move(x=1) for move(targets={"x": 1})."""
    open_ones = []
    for name, p in props.items():
        for option in p.get("anyOf") or [p]:
            values = option.get("additionalProperties")
            if (option.get("type") == "object" and isinstance(values, dict) and isinstance(args.get(name) or {}, dict)
                    and not any(_coerce(v, values)[1] for v in stray.values())):
                open_ones.append(name)
                break
    return open_ones[0] if stray and len(open_ones) == 1 else None
