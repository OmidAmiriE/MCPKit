"""review.py on small made-up runs, and the error line it reports."""
import json
import tempfile
from pathlib import Path

from mcpkit import review
from mcpkit.codecheck import error_kind, error_line

KEY = ("Error, no attempt saved:\nTraceback (most recent call last):\n  File \"<your code>\", line 5, in <module>\n"
       "KeyError: 'key \"a_1\" not found'\nHint: There is no 'a_1'.\nDocumentation of what that line calls:\nlist.append(x)\n    Append to the end.")


def test_error_line_is_the_exception_not_the_advice_after_it():
    assert error_line(KEY).startswith("KeyError: ")
    assert error_kind(error_line(KEY)) == error_kind(error_line(KEY.replace("a_1", "b_22")))
    assert "not found" in error_kind(error_line(KEY))      # a message that is quoted whole still says which mistake it is
    found = error_line("Error:\nNameError, found before it started, so nothing ran:\nline 3: `x`: 'x' is defined nowhere\nUse the docs tool.")
    assert found.startswith("NameError: line 3")
    assert error_line("Not run: the code has these mistakes:\n  line 2: bad\nFix them.") == "line 2: bad"
    assert error_line("volme: there is no such argument. Did you mean volume?").startswith("volme") and error_line("") == ""


def test_a_chat_log():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "agents" / "solo" / "chat.jsonl"
        f.parent.mkdir(parents=True)
        rows = []
        for text in (KEY, KEY.replace("a_1", "a_2"), "Saved"):
            rows += [{"role": "assistant", "text": "", "calls": [{"name": "run_code", "args": '{"code": "same"}'}]}, {"role": "tool", "text": text}]
        f.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
        calls, _ = review.read(f)
        r = review.review(calls, ["run_code", "docs"])
        assert r["tools"] == {"run_code": (3, 2)} and r["mistakes"][0][0] == 2 and r["again"] == [("run_code", 2)] and r["unused"] == ["docs"]
        assert "2x run_code: KeyError" in review.report(d)


def test_a_stream_with_a_refused_argument():
    with tempfile.TemporaryDirectory() as d:
        use = lambda i, name, a: {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": "mcp__house__" + name, "input": a}]}}
        res = lambda i, t, bad=False: {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": [{"type": "text", "text": t}], "is_error": bad}]}}
        rows = [{"type": "system", "subtype": "init", "tools": ["mcp__house__move", "mcp__house__look", "Read"]},
                use("1", "move", {"volme": 1}), res("1", "volme: there is no such argument. Did you mean volume?", True),
                use("2", "move", {"volume": 1}), res("2", "ok"), use("3", "move", {"volume": 1})]
        (Path(d) / "ai_transcript.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        (Path(d) / "debrief.md").write_text("All went well today. What was missing: a way to see the lamp.", encoding="utf-8")
        text = review.report(d)
        assert "move: 3 (1)" in text and "Did you mean volume" in text and "Never used:\n  look" in text and "a way to see the lamp" in text
        assert "1 call(s) have no saved result" in text and "no saved conversation" in review.report(Path(d) / "nothing")


def test_the_words_of_a_project():
    with tempfile.TemporaryDirectory() as d:
        use = lambda i, name: {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": "mcp__house__" + name, "input": {}}]}}
        res = lambda i, t: {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": t}]}}
        rows = [use("1", "bake"), res("1", "Done.\nTaste test: FAIL\n- too salty\n- cold"), use("2", "bake"), res("2", "Oven failed: no power"),
                use("3", "bake"), res("3", "Done.\nTaste test: FAIL\n- too salty"), use("4", "let_rise"), res("4", "ok"), use("5", "let_rise"), res("5", "ok")]
        (Path(d) / "bake.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        (Path(d) / "NOTES_TO_US.md").write_text("I wish the oven had a window to look through.", encoding="utf-8")
        f = Path(d) / "review.json"
        f.write_text(json.dumps({"failed": "^Oven failed|Taste test: FAIL\n- ([^\n]+)", "streams": ["bake.jsonl"],
                                 "feedback": ["NOTES_TO_US.md"], "waits": ["let_rise"]}), encoding="utf-8")
        own = review.words(f)
        text = review.report(d, words=own)
        assert "bake: 3 (3)" in text and "2x bake: too salty" in text and "a window to look through" in text and "same answer" not in text
        assert "no saved conversation" in review.report(d)                 # without the project's words
        saved, review.WORDS = review.WORDS, f                              # a review.json next to the kit is found by itself
        try:
            assert review.words() == own
        finally:
            review.WORDS = saved
