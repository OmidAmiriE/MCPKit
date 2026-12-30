"""Rules that keep an agent's conversation (OpenAI-style messages) small and current.
Each works on the list in place or returns a new one, and says whether it changed anything (a change means the
model's cached prompt prefix is gone).

    prune_images(messages, keep=4)                      # only the newest pictures stay
    prune_failures(messages, failed, tool="run_code")   # old failed code runs shrink to one line
    prune_repeats(messages, ("docs", "query"))          # identical read-only calls: older copies shrink to one line
    fold_old(messages, summarize, context=32768)        # old tool results fold into a running log
    settled(messages)                                   # the conversation without an unanswered trailing call
    Repeats().count(name, args, out, state)             # a call made again with nothing changed in between

fold_old and the compaction a loop does when the context is full both need a model call; the caller passes it.
"""
import json

from .model import estimate_tokens

PICTURES_REMOVED = " [seen; pictures removed from context]"
SAME_RESULT = "[same result as a later identical call]"
LOG_HEAD = "Log of your earlier steps (their full results are no longer shown):\n"

SUMMARY_PROMPT = """You keep the running log of an agent's work. Below are the log so far and the agent's next steps (its tool calls and their results), which it will no longer see.
Write the updated log: what was tried and what happened, mistakes not to repeat, numbers it will need, and what remains to do.
Keep everything from the log so far that still matters. Under 350 words. Plain text."""

COMPACT_PROMPT = """Your conversation is getting long and will be shortened. Write a summary for yourself that you will see instead of the conversation so far.
Include: what you tried and what happened, what is still wrong, what you plan to do next, and any numbers you will need.
Do not repeat your task; you will see it again. Under 400 words. Plain text, no tool calls."""


def clip(s, n=3000):
    """s cut to about n characters, keeping its start and end (a traceback's last line matters)."""
    s = str(s)
    return s if len(s) <= n else s[: n // 2] + f"\n... [{len(s) - n} characters cut] ...\n" + s[-n // 2:]


def text_of(content):
    return content if isinstance(content, str) else " ".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def pictures_in(m):
    c = m.get("content")
    return sum(1 for p in c if p.get("type") == "image_url") if isinstance(c, list) else 0


def prune_images(messages, keep, start=2, note=PICTURES_REMOVED):
    """Messages before index start (system, task) keep their pictures. Of later pictures only the newest keep stay
    (the newest picture message always stays whole); older picture messages become their text plus note."""
    changed, kept = False, 0
    idx = [i for i, m in enumerate(messages) if i >= start and isinstance(m.get("content"), list)]
    for i in reversed(idx):
        n = pictures_in(messages[i])
        if kept == 0 or kept + n <= keep:
            kept += n
            continue
        messages[i] = {"role": "user", "content": text_of(messages[i]["content"]) + note}
        changed = True
    return changed


def tool_calls(messages):
    for m in messages:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                yield c


def prune_failures(messages, failed, tool="run_code", done=None, blank=None, short="FAILED (details removed): "):
    """failed: {call id: one line about the failure}. Every failed call of that tool except the latest call of it has
    its arguments replaced by blank(arguments dict) and its result by short + the line. done: a set of call ids
    already blanked (kept by the caller, so their arguments are not rewritten again)."""
    if not failed:
        return False
    done = set() if done is None else done
    blank = blank or (lambda args: {"code": "# [code of a failed attempt removed]", "note": args.get("note", "")})
    last = None
    for c in tool_calls(messages):
        if c["function"]["name"] == tool:
            last = c.get("id")
    changed = False
    for m in messages:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                cid = c.get("id")
                if cid in failed and cid != last and cid not in done:
                    try:
                        args = json.loads(c["function"]["arguments"])
                        args = args if isinstance(args, dict) else {}
                    except ValueError:
                        args = {}
                    c["function"]["arguments"] = json.dumps(blank(args))
                    done.add(cid)
                    changed = True
        elif m.get("role") == "tool" and m.get("tool_call_id") in failed and m.get("tool_call_id") != last:
            text = short + failed[m["tool_call_id"]]
            if m["content"] != text:
                m["content"] = text
                changed = True
    return changed


def _same_arguments(raw):
    """A call's arguments (JSON text) in one fixed form, so key order and spaces make no difference."""
    try:
        return json.dumps(json.loads(raw), sort_keys=True)
    except (TypeError, ValueError):   # not JSON text: as it is
        return json.dumps(raw, sort_keys=True)


def prune_repeats(messages, read_only, note=SAME_RESULT):
    """Calls of the read_only tools made again with the same arguments and the same result: the older results
    become note."""
    calls = {c.get("id"): c["function"]["name"] + _same_arguments(c["function"].get("arguments"))
             for c in tool_calls(messages) if c["function"]["name"] in read_only}
    seen, changed = set(), False
    for m in reversed(messages):
        if m.get("role") != "tool" or m.get("tool_call_id") not in calls:
            continue
        key = (calls[m["tool_call_id"]], m["content"])
        if key in seen and m["content"] != note:
            m["content"] = note
            changed = True
        seen.add(key)
    return changed


def step_lines(messages):
    """Old steps as lines for a summary: CALL, SAID, RESULT, NOTE."""
    lines = []
    for x in messages:
        if x.get("role") == "assistant":
            for c in x.get("tool_calls") or []:
                lines.append(f"CALL {c['function']['name']} {clip(c['function'].get('arguments') or '', 400)}")
            if x.get("content"):
                lines.append("SAID " + clip(x["content"], 300))
        elif x.get("role") == "tool":
            lines.append("RESULT " + clip(str(x.get("content")), 700))
        else:
            lines.append("NOTE " + clip(text_of(x.get("content")), 300))
    return lines


def step_tokens(messages, estimate=estimate_tokens):
    """How much of the prompt these steps take: their text and pictures, and the arguments of their calls (estimate
    leaves those out; code an agent wrote is often longer than the reply it got)."""
    args = "".join(str(c["function"].get("arguments") or "") for c in tool_calls(messages))
    return estimate(messages) + estimate([{"role": "user", "content": args}])


def fold_plan(messages, context, fold_at=0.40, keep_share=0.20, keep_min=3, estimate=estimate_tokens, least=0.08):
    """Where to fold: (h, cut) when the conversation passes fold_at of the context, else None. h is the first
    assistant message; messages[h:cut] are the old steps to fold (whole turns), messages[cut:] the newest tool
    results that fit in keep_share of the context (never fewer than keep_min).
    least: wait until the steps to fold take this share of the context. What always stays (task, its pictures, the
    log, the newest results) can be over fold_at by itself; without least every few steps would then cost a summary
    call and a re-read of the prompt, to save next to nothing."""
    m = messages
    h = next((i for i, x in enumerate(m) if x.get("role") == "assistant"), None)
    if h is None:
        return None
    tools = [i for i in range(h, len(m)) if m[i].get("role") == "tool"]
    if len(tools) <= keep_min or estimate(m) <= fold_at * context:
        return None
    k = len(tools) - keep_min
    while k > 0 and estimate(m[tools[k - 1]:]) <= keep_share * context:
        k -= 1
    if k == 0:
        return None
    cut = max((i for i in range(h, tools[k] + 1) if m[i].get("role") == "assistant"), default=None)
    if cut is None or cut <= h or step_tokens(m[h:cut], estimate) < least * context:
        return None
    return h, cut


def previous_log(messages, h, head=LOG_HEAD):
    prev = ""
    for x in messages[:h]:
        c = x.get("content")
        if isinstance(c, str) and c.startswith(head):
            prev = c[len(head):]
    return prev


def folded(messages, h, cut, log, head=LOG_HEAD):
    """The conversation with messages[h:cut] replaced by one user message holding the running log."""
    keep = [x for x in messages[:h] if not (isinstance(x.get("content"), str) and x["content"].startswith(head))]
    return keep + [{"role": "user", "content": head + log}] + messages[cut:]


def fold_old(messages, summarize, context, fold_at=0.40, keep_share=0.20, keep_min=3, estimate=estimate_tokens, head=LOG_HEAD, least=0.08):
    """Old tool results describe states that no longer exist and mislead ("Less Context, Better Agents"): once the
    conversation passes fold_at of the context, keep the newest results that fit in keep_share in full and fold the
    older steps into one running log. summarize(previous log, lines) -> the new log (a model call, the caller's).
    Returns (new messages, number of messages folded, log), or None when nothing is folded."""
    plan = fold_plan(messages, context, fold_at, keep_share, keep_min, estimate, least)
    if not plan:
        return None
    h, cut = plan
    prev = previous_log(messages, h, head)
    log = summarize(prev, step_lines(messages[h:cut]))
    if not (log or "").strip():   # no summary came back: keep the steps rather than lose them
        return None
    return folded(messages, h, cut, log, head), cut - h, log


def summary_request(prev, lines, task="", system=SUMMARY_PROMPT):
    """The messages for a summarize call."""
    return [{"role": "system", "content": system},
            {"role": "user", "content": (f"Task of the agent: {clip(task, 600)}\n\n" if task else "")
             + f"Log so far:\n{prev or '(none)'}\n\nNext steps:\n" + "\n".join(lines)}]


def settled(messages):
    """The messages without a trailing tool call that has no answer yet (an agent waiting on something)."""
    m = messages
    for i in range(len(m) - 1, -1, -1):
        if m[i].get("role") == "assistant" and m[i].get("tool_calls"):
            ids = {c.get("id") for c in m[i]["tool_calls"]}
            answered = {x.get("tool_call_id") for x in m[i + 1:] if x.get("role") == "tool"}
            return m if ids <= answered else m[:i]
    return m


class Repeats:
    """A small model given the same context tends to make the same call again and again. count() says how many times
    a call has now been made with the same arguments while state (anything the caller says changes the world) stayed
    the same, when it should be pointed out: the result is the same as last time, or the tool is in always (calls
    whose repeating is a mistake whatever they return). Else None."""

    def __init__(self, always=()):
        self.always, self.seen = set(always), {}

    def count(self, name, args, out, state=None):
        key = name + json.dumps(args, sort_keys=True)
        prev = self.seen.get(key)
        same_state = prev is not None and prev[0] == state
        self.seen[key] = (state, prev[1] + 1 if same_state else 1, out)
        if (same_state and prev[2] == out) or (same_state and name in self.always):
            return self.seen[key][1]
        return None
