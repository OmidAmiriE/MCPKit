"""codecheck: the shared checks for agent-written code."""
import ast

from mcpkit import codecheck as cc


def test_syntax_error_with_caret():
    s = cc.syntax("x = (1,\ny = 2", feature_version=(3, 11))
    assert s.line >= 1 and s.message and s.caret.endswith("^")
    assert cc.syntax("x = 1") is None


def test_free_names_see_every_way_a_name_is_defined():
    code = ("import math as m\nfrom os import path\ndef f(a, *b, **c):\n    global g\n    g = a\n    return b, c\n"
            "try:\n    pass\nexcept ValueError as e:\n    print(e)\nfor i in range(3): pass\n"
            "match q:\n    case {'k': v, **rest}: print(v, rest)\n    case [first, *others]: print(first, others)\n"
            "print(m, path, i, undefined_one)\n")
    assert cc.free_names(ast.parse(code), known={"q"}) == {"undefined_one": 15}
    assert cc.free_names(ast.parse("print(PART)"), known={"PART"}) == {}


def test_dynamic_code_is_recognised():
    assert cc.looks_dynamic("exec('y=1')") and cc.looks_dynamic("from math import *") and not cc.looks_dynamic("x.executor(1)")


def test_close_names_and_hints():
    assert cc.close("volme", ["volume", "brightness", "_private"]) == ["volume"]
    assert cc.close("brig", ["brightness", "brightness_step", "color"]) == ["brightness", "brightness_step"]   # names that contain it
    assert cc.key_hint("airspeed", "r", ["ias", "airspeed_kt"]).startswith("There is no 'airspeed' in r. Close names: airspeed_kt.")
    assert cc.key_hint("x", "goal", []) == "goal is empty."
    assert cc.name_hint("lenght", ["length", "width"]) == "'lenght' does not exist here. Close names: length."


def test_user_lines_come_from_the_agents_own_code():
    try:
        exec(compile("a = 1\nb = {}['k']", "your code", "exec"), {})
    except KeyError as e:
        assert cc.user_lines(e, "your code") == [2]


def test_listing():
    assert cc.listing([]) is None and cc.listing(["one"]) == "one"
    text = cc.listing([f"p{i}" for i in range(8)], limit=6)
    assert text.startswith("8 problems, fix them all:") and "- p5" in text and "- p6" not in text and "2 more" in text


def test_signatures_of_the_functions_on_a_line():
    import math
    from mcpkit import codecheck as c
    def f(a, b=2, *rest, k, m="x", **more): pass
    def g(a, *, k=1): pass
    assert c.signature(f) == "f(a, b=2, *rest, k, m='x', **more)" and c.signature(g) == "g(a, *, k=1)"
    assert c.signature(lambda x, lo: x, "clamp") == "clamp(x, lo)"
    assert c.signature(math.atan2) == "atan2(y, x)" and c.signature(min) is None
    space = {"g": g, "atan2": math.atan2, "float": float, "min": min, "n": 3}
    code = "x = 1\ny = g(\n    atan2(1),\n    min(1, 2), float(3), n(1), gone(2))\nz = g(1)"
    assert c.called(code, 3, space) == [("g", "g(a, *, k=1)"), ("atan2", "atan2(y, x)")]
    assert c.called(code, 1, space) == [] and c.called("x = (", 1, space) == []


def test_what_a_helper_gives_back_and_where_it_broke():
    from mcpkit import codecheck as c
    lib = "def place(r):\n    def inner():\n        return 9\n    if r:\n        return None\n    return r['a'], 2\ndef nothing(r):\n    pass\n"
    assert c.returns(lib, "place") == "2 values" and c.returns(lib, "nothing") is None and c.returns(lib, "gone") is None
    more = "def d(r):\n    return {'level': 1, **r}\ndef e(r):\n    return r + 1\ndef f(r):\n    return " + " + ".join(["r"] * 40)
    assert c.returns(more, "d") == "a dict with level and more" and c.returns(more, "e") == "r + 1" and c.returns(more, "f") is None
    assert c.returns("def g(r):\n    out = 1\n    return out", "g") is None   # a variable's name says nothing
    space = {}
    exec(compile("def place(r):\n    return r['a']", "blocks", "exec"), space)
    try:
        exec(compile("place({'b': 1})", "your code", "exec"), space)
    except KeyError as exc:
        frame = c.last_frame(exc, "blocks")
        assert frame.f_code.co_name == "place" and frame.f_locals["r"] == {"b": 1} and c.last_frame(exc, "other") is None


def test_which_dict_a_missing_key_was_looked_up_in():
    from mcpkit import codecheck as c
    ds = {"goal": {"level": 1}, "r": {"level": 0, "t": 1}, "state": {}}
    assert c.looked_in("x = goal['level'] - r['levl']", "levl", ds) == "r"          # not goal, which is on the line too
    assert c.looked_in('x = goal[ "warmth" ] - r["now"]', "warmth", ds) == "goal"
    assert c.looked_in("x = r['level'] + state['level']", "level", ds) == "state"      # the others have it
    assert c.looked_in("x = r['a'] + goal['a']", "a", ds) == "r" and c.looked_in("x = goal['a'] + r['a']", "a", ds) == "goal"
    assert c.looked_in("return r[key] - old", "speed", ds) == "r"                   # the key came in a variable
    assert c.looked_in("x = other['a']", "a", ds) is None and c.looked_in("x = r['a']", "a", {}) is None
    assert c.looked_in("x = bigr['a']", "a", ds) is None and c.looked_in("x = r['a.b(']", "a.b(", ds) == "r"
