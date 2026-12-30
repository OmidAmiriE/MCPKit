"""The shared model call (model.py), with a stand-in post."""
from mcpkit import model as mm


def reply(content="hi", finish="stop", **more):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}, **more}


def test_the_body_keeps_within_the_context_and_switches_thinking_per_role():
    m = mm.Model(model="q", context=1000, max_tokens=500, sampling=lambda role: {"top_k": 20, "temperature": 0.6},
                 think=lambda role: None if role is None else role != "plain", think_explicit=False)
    msgs = [{"role": "user", "content": "x" * 3300}]                 # about 1000 tokens: no room left
    b = m.body(msgs, role="plain")
    assert b["max_tokens"] == 64 and b["chat_template_kwargs"] == {"enable_thinking": False} and b["top_k"] == 20
    b = m.body([{"role": "user", "content": "hi"}], role="worker", temperature=0.1, tools=[{"type": "function"}])
    assert b["max_tokens"] == 500 and "chat_template_kwargs" not in b and b["temperature"] == 0.1 and b["tool_choice"] == "auto"
    lm = mm.Model(model="q", think=False, think_how="effort")
    assert lm.body([])["reasoning_effort"] == "none"
    assert mm.Model(model="q", think=True).body([])["chat_template_kwargs"] == {"enable_thinking": True}


def test_a_call_is_tried_again_logged_and_hooks_run():
    logs, hooks, answers = [], [], [OSError("refused"), mm.ModelError("HTTP 503"), reply("done", "length", timings={"predicted_per_second": 40.04, "prompt_per_second": 800, "cache_n": 5})]

    def post(body):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    m = mm.Model(model="q", post=post, before_call=lambda: hooks.append("before"), after_call=lambda log: hooks.append("after"),
                 after_fail=lambda attempt: hooks.append(f"fail{attempt}"))
    msg, usage, data = m.call([{"role": "user", "content": "go"}], log=lambda kind, **kw: logs.append((kind, kw)))
    assert msg["content"] == "done" and usage["prompt_tokens"] == 10
    assert hooks == ["before", "fail0", "fail1", "after"]
    assert [k for k, _ in logs] == ["llm_error", "llm_error", "llm_call", "llm_cut_off"]
    assert logs[2][1]["gen_tps"] == 40.0 and logs[2][1]["cached"] == 5 and logs[2][1]["finish"] == "length"
    assert logs[3][1]["answer"] == "done" and 0 < logs[3][1]["repeat_ratio"]


def test_the_last_failure_is_reported():
    m = mm.Model(model="q", post=lambda body: (_ for _ in ()).throw(ValueError("bad json")), tries=2)
    try:
        m.call([])
    except mm.ModelError as exc:
        assert str(exc) == "model failed 2 times: bad json"
    else:
        raise AssertionError("no error")


def test_cut_off_records_tell_a_loop_from_prose():
    loop = mm.cut_off_record({"content": "again and " * 3000})
    import random
    rnd = random.Random(1)
    prose = mm.cut_off_record({"content": " ".join("".join(rnd.choice("etaoinshrdlu") for _ in range(rnd.randint(2, 9))) for _ in range(3000))})
    assert loop["repeat_ratio"] < 0.1 < prose["repeat_ratio"]


def test_a_reply_without_a_message_is_tried_again_and_hooks_cannot_lose_a_reply():
    import http.client
    logs, answers = [], [{"choices": []}, http.client.IncompleteRead(b"x"), reply("ok")]

    def post(body):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    def bad_hook(log):
        raise OSError("gpu check")
    m = mm.Model(model="q", post=post, after_call=bad_hook)
    assert m.call([], log=lambda kind, **kw: logs.append(kind))[0]["content"] == "ok"
    assert logs == ["llm_error", "llm_error", "llm_call", "after_call_failed"] and not answers


def test_tool_calls_are_sent_back_as_strict_json():
    def m(raw):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "t", "arguments": raw}}]}
    good = [m('{"a": 1}')]
    assert mm.valid_calls(good) is good
    import json
    bad = [m('{"code": "a\nb"}'), m('{"code": "cut'), m("")]
    sent = [json.loads(x["tool_calls"][0]["function"]["arguments"]) for x in mm.valid_calls(bad)]
    assert sent == [{"code": "a\nb"}, {"not_valid_json": '{"code": "cut'}, {}]
    assert bad[1]["tool_calls"][0]["function"]["arguments"] == '{"code": "cut'   # the caller's own list is untouched
