"""The context rules (context.py) on small conversations."""
import json

from mcpkit import context as ctx


def call(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def pic(text, n=1):
    return {"role": "user", "content": [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": "x"}}] * n}


def test_only_the_newest_pictures_stay():
    m = [{"role": "system", "content": "s"}, pic("task", 3), pic("r1", 2), pic("r2", 2), pic("r3", 2)]
    assert ctx.prune_images(m, keep=4)
    assert m[1] == pic("task", 3)                                  # the task keeps its pictures
    assert m[2] == {"role": "user", "content": "r1" + ctx.PICTURES_REMOVED}
    assert m[3] == pic("r2", 2) and m[4] == pic("r3", 2)
    assert not ctx.prune_images(m, keep=4)                         # nothing left to do


def test_old_failed_code_runs_shrink_to_one_line():
    m = [{"role": "assistant", "content": "", "tool_calls": [call(1, "run_code", {"code": "x=1/0", "note": "try"})]},
         {"role": "tool", "tool_call_id": "c1", "content": "Traceback ... ZeroDivisionError"},
         {"role": "assistant", "content": "", "tool_calls": [call(2, "run_code", {"code": "y", "note": "again"})]},
         {"role": "tool", "tool_call_id": "c2", "content": "Traceback ... NameError"}]
    failed, done = {"c1": "try -> ZeroDivisionError", "c2": "again -> NameError"}, set()
    assert ctx.prune_failures(m, failed, done=done)
    assert json.loads(m[0]["tool_calls"][0]["function"]["arguments"]) == {"code": "# [code of a failed attempt removed]", "note": "try"}
    assert m[1]["content"] == "FAILED (details removed): try -> ZeroDivisionError"
    assert m[3]["content"] == "Traceback ... NameError" and done == {"c1"}   # the latest run stays whole
    assert not ctx.prune_failures(m, failed, done=done)


def test_repeated_identical_reads_fold_to_one_line():
    m = [{"role": "assistant", "content": "", "tool_calls": [call(1, "docs", {"name": "a"}), call(2, "docs", {"name": "b"})]},
         {"role": "tool", "tool_call_id": "c1", "content": "A"}, {"role": "tool", "tool_call_id": "c2", "content": "B"},
         {"role": "assistant", "content": "", "tool_calls": [call(3, "docs", {"name": "a"}), call(4, "move", {"x": 1})]},
         {"role": "tool", "tool_call_id": "c3", "content": "A"}, {"role": "tool", "tool_call_id": "c4", "content": "ok"}]
    assert ctx.prune_repeats(m, ("docs",))
    assert [x["content"] for x in m if x["role"] == "tool"] == [ctx.SAME_RESULT, "B", "A", "ok"]


def test_the_same_arguments_written_another_way_are_a_repeat():
    def twice(a, b):
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": "docs", "arguments": x}} for i, x in enumerate((a, b))]
        return [x for c in calls for x in ({"role": "assistant", "tool_calls": [c]}, {"role": "tool", "tool_call_id": c["id"], "content": "A"})]
    assert ctx.prune_repeats(twice('{"a":1,"b":2}', '{"b": 2, "a": 1}'), ("docs",))
    assert ctx.prune_repeats(twice('{"a": 1', '{"a": 1'), ("docs",)) and ctx.prune_repeats(twice(None, None), ("docs",))   # no JSON, no arguments
    assert not ctx.prune_repeats(twice('{"a":1,"b":2}', '{"a":2,"b":1}'), ("docs",))
    assert not ctx.prune_repeats(twice('{"a":1}', '{"a":true}'), ("docs",))


def test_old_results_fold_into_a_running_log():
    m = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(8):
        m += [{"role": "assistant", "content": f"step {i}", "tool_calls": [call(i, "look", {"i": i})]},
              {"role": "tool", "tool_call_id": f"c{i}", "content": "r" * 400}]
    asked = []
    got = ctx.fold_old(m, lambda prev, lines: asked.append((prev, lines)) or "LOG", context=1000, fold_at=0.4, keep_share=0.2, keep_min=3)
    new, n, log = got
    assert log == "LOG" and new[2] == {"role": "user", "content": ctx.LOG_HEAD + "LOG"}
    assert new[:2] == m[:2] and new[3]["role"] == "assistant" and len([x for x in new if x["role"] == "tool"]) == 3
    assert asked[0][0] == "" and asked[0][1][0].startswith("CALL look") and n == len(m) - len(new) + 1
    again = ctx.fold_old(new + new[3:], lambda prev, lines: prev + "+MORE", context=1000, keep_min=3)
    assert again[0][2]["content"] == ctx.LOG_HEAD + "LOG+MORE"     # the log is carried on, not doubled
    assert ctx.fold_old(m[:6], lambda p, l: "x", context=1000) is None


def test_settled_drops_an_unanswered_trailing_call():
    m = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [call(1, "a", {}), call(2, "b", {})]},
         {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert ctx.settled(m) == m[:1]
    assert ctx.settled(m + [{"role": "tool", "tool_call_id": "c2", "content": "ok"}]) == m + [{"role": "tool", "tool_call_id": "c2", "content": "ok"}]


def test_repeats_counts_calls_made_again_with_nothing_changed():
    r = Repeats = ctx.Repeats(always=("run_code",))
    assert r.count("docs", {"n": 1}, "A", state=1) is None
    assert r.count("docs", {"n": 1}, "A", state=1) == 2             # same result, nothing changed
    assert r.count("docs", {"n": 1}, "A", state=2) is None          # the world changed
    assert r.count("run_code", {"c": "x"}, "out1", state=2) is None
    assert r.count("run_code", {"c": "x"}, "out2", state=2) == 2    # repeating code is a mistake whatever it returns
    assert Repeats is r


def test_nothing_folds_when_no_summary_comes_back():
    m = [{"role": "user", "content": "task"}]
    for i in range(8):
        m += [{"role": "assistant", "content": "", "tool_calls": [call(i, "look", {"i": i})]}, {"role": "tool", "tool_call_id": f"c{i}", "content": "r" * 400}]
    assert ctx.fold_old(m, lambda prev, lines: "", context=1000) is None


def test_folding_waits_until_there_is_enough_to_fold():
    m = [{"role": "user", "content": "t" * 2000}]     # what always stays is over the limit by itself
    for i in range(4):
        m += [{"role": "assistant", "content": "", "tool_calls": [call(i, "look", {"i": i})]}, {"role": "tool", "tool_call_id": f"c{i}", "content": "r" * 200}]
    assert ctx.fold_plan(m, 1000, keep_share=0.1, least=0) is not None
    assert ctx.fold_plan(m, 1000, keep_share=0.1) is None                 # one small step: not worth a summary
    m[1]["tool_calls"][0]["function"]["arguments"] = "x" * 400            # long arguments (code) count
    assert ctx.fold_plan(m, 1000, keep_share=0.1) is not None
