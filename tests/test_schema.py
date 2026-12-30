"""Schemas from type hints, argument checks, the registry and its helpers."""
import dataclasses
import json
from typing import Annotated, Literal, TypedDict

from mcpkit import Pins, Registry, Result, ToolError, check_object, clip, function_schema, schema_for
from mcpkit.registry import CallLog


class Move(TypedDict, total=False):
    after_seconds: float
    brightness: float | None


@dataclasses.dataclass
class Box:
    lo: list[float]
    hi: list[float]
    name: str = "box"


class FakeModel:   # behaves like a pydantic model, without pydantic
    def __init__(self, **kw):
        self.kw = kw

    @classmethod
    def model_json_schema(cls):
        return {"$defs": {"P": {"title": "P", "type": "object", "properties": {"x": {"type": "number", "title": "X"}}}},
                "title": "FakeModel", "type": "object", "properties": {"p": {"$ref": "#/$defs/P"}},
                "required": ["p"], "additionalProperties": False}

    @classmethod
    def model_validate(cls, v):
        return cls(**v)


def test_schema_for_types():
    assert schema_for(float | None) == {"anyOf": [{"type": "number"}, {"type": "null"}]}
    assert schema_for(dict[str, float]) == {"type": "object", "additionalProperties": {"type": "number"}}
    assert schema_for(list[str]) == {"type": "array", "items": {"type": "string"}}
    assert schema_for(Literal[1, 2]) == {"enum": [1, 2], "type": "integer"}
    assert schema_for(Annotated[float, "metres"]) == {"type": "number", "description": "metres"}
    m = schema_for(Move)
    assert m["additionalProperties"] is False and "required" not in m
    assert m["properties"]["brightness"] == {"anyOf": [{"type": "number"}, {"type": "null"}]}
    b = schema_for(Box)
    assert b["required"] == ["lo", "hi"] and b["properties"]["name"] == {"type": "string"}
    fm = schema_for(FakeModel)
    assert fm == {"type": "object", "properties": {"p": {"type": "object", "properties": {"x": {"type": "number"}}}},
                  "required": ["p"], "additionalProperties": False}


def test_function_schema_defaults():
    def f(topic: str = "all", power: float | None = None, drag: float = 1.0, names: list[str] | None = None, *, n: int):
        pass
    s = function_schema(f)
    assert s["required"] == ["n"]
    assert s["properties"]["topic"] == {"type": "string", "default": "all"}
    assert s["properties"]["drag"] == {"type": "number", "default": 1.0}
    assert s["properties"]["names"]["anyOf"][0] == {"type": "array", "items": {"type": "string"}}


def test_misplaced_arguments_get_one_short_problem_with_the_right_form():
    s = function_schema(lambda targets: None)
    s = {**s, "additionalProperties": False, "properties": {"targets": {"type": "object", "additionalProperties": {"type": "number"}}, "hold": {"type": "number"}}}
    assert s["required"] == ["targets"]
    assert check_object({"line": 90, "speed": 70}, s) == (
        {}, ['line, speed: there is no such argument. Put them inside targets: targets={"line": 90, "speed": 70}'])
    assert check_object({"targets": {"line": 90}, "speed": 70}, s)[1] == [
        'speed: there is no such argument. Put it inside targets: targets={"line": 90, "speed": 70}']
    assert check_object({"line": 90, "hld": 1}, s)[1] == [
        'line: there is no such argument. Put it inside targets: targets={"line": 90}', "hld: there is no such argument. Did you mean hold?"]
    # nothing to suggest: the value wouldn't fit, or it could go in either of two
    text = "goal: there is no such argument. Arguments are: "
    assert check_object({"goal": {"line": 90}}, s)[1] == [text + "targets, hold", "targets is missing (it is required)"]
    two = {**s, "properties": {k: s["properties"]["targets"] for k in ("first", "second")}, "required": []}
    assert check_object({"goal": 1}, two)[1] == [text + "first, second"]
    # an argument that may be left out can be the place too
    maybe = {**s, "properties": {"goal": {"anyOf": [s["properties"]["targets"], {"type": "null"}]}, "code": {"type": "string"}}, "required": ["code"]}
    assert check_object({"line": 90}, maybe)[1] == ['line: there is no such argument. Put it inside goal: goal={"line": 90}', "code is missing (it is required)"]


def test_check_object():
    s = function_schema(lambda brightness=None, contrast=None: None)
    s = {"type": "object", "properties": {"brightness": {"type": "number"}, "count": {"type": "integer"},
                                          "on": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}}},
         "required": ["brightness"], "additionalProperties": False}
    out, problems = check_object({"brightness": "0.5", "count": 3.0, "on": "true", "tags": ["a"]}, s)
    assert problems == [] and out == {"brightness": 0.5, "count": 3, "on": True, "tags": ["a"]}
    _, problems = check_object({"brightnes": 1, "count": 2.5, "on": 1, "tags": [1]}, s)
    assert "brightnes: there is no such argument. Did you mean brightness?" in problems
    assert "count should be a whole number, not 2.5" in problems
    assert "on should be true or false, not a number" in problems
    assert "tags item 0: should be text, not a number" in problems
    assert "brightness is missing (it is required)" in problems
    _, problems = check_object({"zzz": 1}, s)
    assert problems[0].endswith("Arguments are: brightness, count, on, tags")
    _, problems = check_object({"zzz": 1, "yyy": 2, "brightness": 1}, s)
    assert problems == ["zzz, yyy: there is no such argument. Arguments are: brightness, count, on, tags"]
    assert check_object({"x": True}, {"type": "object", "properties": {"x": {"type": "number"}}})[1] == ["x should be a number, not true/false"]
    open_schema = {"type": "object", "properties": {}}   # no additionalProperties: anything goes (JSON schema's rule)
    assert check_object({"x": 1}, open_schema) == ({"x": 1}, [])


def test_registry_decorator_keeps_the_function_and_converts():
    reg = Registry("t")
    seen = {}

    @reg.tool(annotations={"readOnlyHint": True})
    def place(box: Box, moves: list[Move] | None = None, m: FakeModel | None = None) -> str:
        """Place a box."""
        seen.update(box=box, moves=moves, m=m)
        return "ok"
    assert place(Box([0], [1])) == "ok"   # still a plain function
    r = reg.call("place", {"box": {"lo": [0, 0], "hi": [1, "2"]}, "moves": [{"after_seconds": 1}], "m": {"p": {"x": 1}}})
    assert r.text == "ok" and not r.is_error
    assert seen["box"] == Box([0.0, 0.0], [1.0, 2.0]) and seen["moves"] == [{"after_seconds": 1}]
    assert isinstance(seen["m"], FakeModel) and seen["m"].kw == {"p": {"x": 1}}
    t = reg["place"].mcp()
    assert t["annotations"] == {"readOnlyHint": True} and t["description"] == "Place a box."
    assert reg["place"].openai()["function"]["parameters"] == t["inputSchema"]
    assert reg["place"].anthropic()["input_schema"] == t["inputSchema"]
    r = reg.call("place", {"box": {"lo": [0]}})
    assert r.is_error and r.text == "Not done: place got a bad argument: box hi is missing (it is required)."


def test_registry_from_openai_dicts_and_returns():
    reg = Registry("house", validate=False)
    calls = []
    reg.add_openai([{"type": "function", "function": {"name": "render", "description": "R.", "parameters": {
        "type": "object", "properties": {"view": {"type": "string"}}, "required": ["view"]}}},
        {"type": "function", "function": {"name": "finish"}}],
        lambda name, args: calls.append((name, args)) or (f"did {name}", ["a.png"]))
    assert reg.names() == ["render", "finish"]
    assert reg["finish"].schema == {"type": "object", "properties": {}}
    r = reg.call("render", {"view": 3})   # validate=False: passed through as is
    assert r.text == "did render" and r.images == ["a.png"] and calls == [("render", {"view": 3})]
    reg.remove("render")
    assert reg.call("render").text == "No tool called render."
    reg.add("x", "", {}, lambda a: {"a": 1})
    r = reg.call("x")
    assert json.loads(r.text) == {"a": 1} and r.structured == {"a": 1}


def test_tool_error():
    reg = Registry("t")

    @reg.tool()
    def f() -> str:
        raise ToolError("not now")
    assert reg.call("f").is_error and reg.call("f").text == "not now"


def test_clip():
    assert clip("abc", 5) == "abc"
    assert clip("a" * 10, 4) == "aa\n... [6 characters cut] ...\naa"
    assert clip("a" * 10, 4, "end") == "aaaa\n... [6 characters cut]"


def test_pins():
    p = Pins()
    assert p.prefix() == ""
    p.set("lamp", "lamp failed: voltage low")
    assert p.prefix().startswith("ATTENTION, until you acknowledge it: lamp failed: voltage low.")
    assert p.ack(["lamp", "contrast"]) == ["contrast"]
    assert p.prefix() == ""
    p.sync({})   # recovered
    p.sync({"lamp": "lamp failed again"})
    assert "again" in p.prefix()


def test_call_log(tmp=None):
    import tempfile, os
    d = tempfile.mkdtemp()
    log = CallLog(os.path.join(d, "calls.jsonl"))
    log.write("a", {"x": 1}, Result("ok"), 0.01)
    log.write("b", {}, Result("bad", is_error=True), 0.02)
    lines = [json.loads(l) for l in open(log.path, encoding="utf-8")]
    assert [l["tool"] for l in lines] == ["a", "b"] and lines[0]["seconds_since_last_reply"] is None
    assert lines[1]["is_error"] is True and lines[1]["seconds_since_last_reply"] is not None
    assert log.summary()["tool_calls"] == 2
