"""What each step of a finished run took: its tokens and its seconds. A step is one reply of the model.

    record = steps.record("ai_transcript.jsonl")                        # Claude Code: the saved stream-json of the run
    record = steps.record("agy_stream.jsonl", agy_log="agy_log.jsonl")  # agy: its own events; the log only adds the clock times
    steps.save(record, "steps.json")
    record = steps.record("codex_stream.jsonl")                         # Codex: its own events
    python steps.py <stream.jsonl> [--agy-log <file>] [--server <name>] [--save <file>]

It only reads what a run has saved, and starts nothing. Save the record right after a run: Claude Code deletes old sessions.

    {"source": "claude" | "agy" | "codex", "model", "sessions": [ids],
     "steps": [{"step": 1, "started", "ended", "seconds", "output_tokens", "thinking_tokens",
                "new_input_tokens", "cache_write_tokens", "cache_read_tokens", "tools": [names]}],
     "summaries": [{"after_step", "ended", "seconds", "tokens_before", "tokens_after"}],
     "after": [steps] or None, "total": {the run's own total}, "adds_up": True | False | None, "problems": [text]}

- None is a number the logs don't have. It is never worked out from something else.
- output_tokens: everything the model wrote, its thinking included; thinking_tokens is the part of it that was thinking.
- new_input_tokens are the ones that were neither read from the cache nor saved to it.
- seconds: until the reply was complete, from the last thing the model was given (the prompt, a tool's result, a summary).
  Tools don't count, waiting for the server does, tries that failed too. A tool can already run while its reply is still
  being written; that time is the reply's.
- summaries: extra calls that shorten a long conversation. They are no steps, and the total leaves them out too. Codex also
  gives their tokens, but not the size of the conversation before and after.
- after: what was asked in the same conversation once the run was over, such as a debrief. None: not known (agy's stream ends
  with the run).
- adds_up: do the steps come to the run's own total ("usage" of its result; not Claude Code's modelUsage, which has the
  summaries in it)? None: there is no total, as in a run that was stopped.

Claude's tokens come from its session file, as the stream only has the count from the start of a reply. Codex's come from its
own record of the conversation, as its stream only has the total. agy's log gives whole
seconds, so a step's started and ended can be a second off; its seconds are agy's own and exact.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

if not __package__:   # started as a file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpkit import codex, signin
from mcpkit.events import FromAgy, codex_usage

TOKENS = {"output_tokens": "output_tokens", "new_input_tokens": "input_tokens",
          "cache_write_tokens": "cache_creation_input_tokens", "cache_read_tokens": "cache_read_input_tokens"}


def _rows(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue   # a last line cut off, or words of the program itself
        if isinstance(row, dict):
            out.append(row)
    return out


def _time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


def _clock(when):
    return when.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z") if when else None


def record(stream, *, projects=None, agy_log=None, server=None):
    """The record of one saved run. projects: where Claude Code keeps the sessions (for Codex: its folder), when it isn't one
    of the usual two places (yours, and the test agents' own); server: the MCP server's name, for agy's tool names."""
    rows = _rows(stream)
    if any(isinstance(r.get("event"), str) for r in rows):   # Claude's partial messages have an "event" too, but not a word
        return _agy(rows, _rows(agy_log) if agy_log else [], server)
    if any(r.get("type") == "thread.started" for r in rows):
        return _codex(rows, [Path(projects)] if projects else [Path.home() / ".codex", codex.home()])
    return _claude(rows, [Path(projects)] if projects else [Path.home() / ".claude" / "projects", signin.folder() / "setup" / "projects"])


def _session(sid, places):
    """The session's file. Where a copy was made to resume it, the longest one has everything."""
    found = [f for place in places for f in place.glob(f"*/{sid}.jsonl")]
    return max(found, key=lambda f: f.stat().st_size, default=None)


def _claude(stream, places):
    ids, cut_ids, sessions, results = set(), set(), [], []   # ids, cut_ids: the replies and summaries of this run
    for ev in stream:
        sid = ev.get("session_id")
        if sid and sid not in sessions:
            sessions.append(sid)
        msg = ev.get("message") or {}
        if ev.get("type") == "assistant" and msg.get("model") != "<synthetic>" and not ev.get("parent_tool_use_id"):   # not Claude Code's own words, nor a subagent's
            ids.add(msg.get("id"))
        elif ev.get("subtype") == "compact_boundary":
            cut_ids.add(ev.get("uuid"))
        elif ev.get("type") == "result":
            results.append(ev)
    problems, steps, summaries, after, seen, model = [], [], [], [], set(), None
    for sid in sessions:
        file = _session(sid, places)
        if not file:
            problems.append(f"the session file {sid}.jsonl is gone, so its steps are missing")
            continue
        given, replies, order, cuts = None, {}, [], []   # given: when the model last got something to answer
        for row in _rows(file):
            if row.get("isSidechain"):
                continue
            when, kind, msg = _time(row.get("timestamp")), row.get("type"), row.get("message") or {}
            if kind == "assistant" and msg.get("id") and msg.get("model") != "<synthetic>":
                mid = msg["id"]
                if mid not in replies:
                    replies[mid] = {"start": given, "tools": [], "model": msg.get("model")}
                    order.append(mid)
                r = replies[mid]
                r["end"], r["usage"], r["stop"] = when, msg.get("usage") or {}, msg.get("stop_reason")
                r["tools"] += [b.get("name") for b in msg.get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use"]
            elif when and (kind == "user" or row.get("subtype") == "compact_boundary"):
                given = max(given, when) if given else when
                if kind != "user" and row.get("uuid") in cut_ids:
                    cuts.append((len(order), when, row.get("compactMetadata") or {}))
                    cut_ids.remove(row["uuid"])   # a session that goes on from another has a copy of its rows
        mine = [i for i, mid in enumerate(order) if mid in ids and mid not in seen]
        for i in mine:
            r = replies[order[i]]
            whole = r["stop"] is not None   # without it the reply was cut off, and its numbers are not the last ones
            use = r["usage"] if whole else {}
            steps.append(_claude_step(r, use, whole, len(steps) + 1))
            if not whole:
                problems.append(f"step {len(steps)} was cut off, so its tokens and seconds are not known")
            model = model or r["model"]
        for at, when, meta in cuts:
            ms = meta.get("durationMs")
            summaries.append({"after_step": len(steps) - sum(i >= at for i in mine), "ended": _clock(when),
                              "seconds": round(ms / 1000, 3) if ms is not None else None,
                              "tokens_before": meta.get("preTokens"), "tokens_after": meta.get("postTokens")})
        if mine:
            for mid in order[mine[-1] + 1:]:
                if mid not in ids:
                    r = replies[mid]
                    after.append(_claude_step(r, r["usage"] if r["stop"] is not None else {}, r["stop"] is not None, len(after) + 1))
        seen.update(order)
    lost = len(ids - seen)
    if not sessions:
        problems.append("the stream names no Claude Code session (a local model's run, for example), so there are no steps to read")
    elif lost and not any("is gone" in p for p in problems):
        problems.append(f"{lost} replies of the stream are not in the session file")
    totals = [r["usage"] for r in results if r.get("usage")]
    total = {ours: sum(u.get(theirs) or 0 for u in totals) for ours, theirs in TOKENS.items()} if totals else None
    return _done({"source": "claude", "model": model, "sessions": sessions, "steps": steps, "summaries": summaries, "after": after, "total": total}, problems)


def _claude_step(r, use, whole, number):
    details = use.get("output_tokens_details") or {}
    return {"step": number, "started": _clock(r["start"]), "ended": _clock(r["end"]) if whole else None,
            "seconds": round((r["end"] - r["start"]).total_seconds(), 3) if whole and r["start"] and r["end"] else None,
            "output_tokens": use.get("output_tokens"), "thinking_tokens": details.get("thinking_tokens"),
            **{ours: use.get(theirs) for ours, theirs in TOKENS.items() if ours != "output_tokens"}, "tools": r["tools"]}


def _agy(stream, log, server):
    names, model, sessions, total, steps, problems = FromAgy(server), None, [], None, [], []
    began = {r.get("step_index"): _time(r.get("created_at")) for r in log if r.get("type") == "PLANNER_RESPONSE"}
    tools = set()
    for ev in stream:
        su = ev.get("step_update") or {}
        if ev.get("event") == "init":
            model = (ev.get("init") or {}).get("model")
            sessions.append(ev.get("conversation_id"))
        elif su.get("step_type") == "agent_response" and su.get("state") in ("DONE", "ERROR"):
            use, start, seconds = su.get("usage") or {}, began.get(su.get("step_index")), su.get("duration_seconds")
            steps.append({"step": len(steps) + 1, "started": _clock(start),
                          "ended": _clock(start + timedelta(seconds=seconds)) if start and seconds is not None else None,
                          "seconds": round(seconds, 3) if seconds is not None else None, "output_tokens": use.get("output_tokens"),
                          "thinking_tokens": use.get("thinking_tokens"), "new_input_tokens": use.get("input_tokens"),
                          "cache_write_tokens": None, "cache_read_tokens": use.get("cache_read_tokens"), "tools": []})
            if use.get("output_tokens") is None:
                problems.append(f"step {len(steps)} has no token count")
        elif su.get("step_type") == "tool" and su.get("step_index") not in tools:
            tools.add(su.get("step_index"))
            if steps:
                steps[-1]["tools"].append(names.name(su.get("tool_info") or {"name": su.get("tool_name")})[0])
        elif ev.get("event") == "result":
            res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
            use = res.get("usage")
            total = {"output_tokens": use.get("output_tokens"), "new_input_tokens": use.get("input_tokens"),
                     "cache_write_tokens": None, "cache_read_tokens": use.get("cache_read_tokens")} if use else None
    return _done({"source": "agy", "model": model, "sessions": sessions, "steps": steps, "summaries": [], "after": None, "total": total}, problems)


def _codex(stream, places):
    """One start of Codex is one turn, and its record has a line with the tokens at the end of each reply."""
    sid = next(r.get("thread_id") for r in stream if r.get("type") == "thread.started")
    said = next((r["usage"] for r in reversed(stream) if r.get("type") == "turn.completed" and r.get("usage")), None)
    rec, problems = {"source": "codex", "model": None, "sessions": [sid], "steps": [], "summaries": [], "after": [], "total": None}, []
    file = next((f for f in (codex.session_file(sid, p) for p in places) if f), None)
    if not file:
        problems.append(f"Codex's record of the conversation {sid} is gone, so its steps are missing")
        rec["total"] = _codex_tokens(said) if said else None
        return _done(rec, problems)
    turns, given, tools, replied, waiting = {}, None, [], False, False   # waiting: the last call still counts as a reply
    for row in _rows(file):
        when, kind, p = _time(row.get("timestamp")), row.get("type"), row.get("payload") or {}
        if kind == "response_item":
            if p.get("type") in ("function_call", "custom_tool_call"):
                tools.append("__".join(x for x in (p.get("namespace"), p.get("name")) if x and x != "functions"))
                replied = True
            elif p.get("role") == "assistant" or p.get("type") == "reasoning":
                replied = True
            elif p.get("role") == "user" or str(p.get("type")).endswith("_call_output"):
                given = when
        elif kind == "token_usage_record":
            turn = turns.setdefault(p.get("turn_id"), {"steps": [], "summaries": []})
            turn["model"] = p.get("model")
            turn["steps"].append({"started": _clock(given), "ended": _clock(when), "seconds": round((when - given).total_seconds(), 3) if when and given else None,
                                  **_codex_tokens(p.get("usage")), "thinking_tokens": (p.get("usage") or {}).get("reasoning_output_tokens"), "tools": tools})
            if not replied:   # nothing came of it for the conversation: it was a call for a summary
                _codex_summary(turn)
            tools, waiting = [], replied
            replied = False
        elif kind == "compacted" and turns:   # the call before it made this summary
            if waiting:
                _codex_summary(turn)
            given, waiting = when, False
    turns, before, at = list(turns.values()), dict.fromkeys(TOKENS, 0), 0
    if said:   # the total of a resumed conversation has the turns before it in it, so it also says which turn this run was
        so_far = dict(before)
        for i, turn in enumerate(turns):
            earlier, so_far = so_far, {k: n + sum(s[k] or 0 for s in turn["steps"]) for k, n in so_far.items()}
            if so_far == _codex_tokens(said):
                at, before = i, earlier
                break
        rec["total"] = {k: n - before[k] for k, n in _codex_tokens(said).items()}
    elif len(turns) > 1:
        problems.append("the run was stopped and its conversation went on later; its first turn is taken for the run")
    if turns:
        rec["model"], rec["summaries"] = turns[at]["model"], turns[at]["summaries"]
        rec["steps"] = [{"step": i, **s} for i, s in enumerate(turns[at]["steps"], 1)]
        rec["after"] = [{"step": i, **s} for i, s in enumerate((s for t in turns[at + 1:] for s in t["steps"]), 1)]
    return _done(rec, problems)


def _codex_summary(turn):
    """The last call of the turn was no step but a summary."""
    call = turn["steps"].pop()
    del call["tools"]
    turn["summaries"].append({"after_step": len(turn["steps"]), **call, "tokens_before": None, "tokens_after": None})


def _codex_tokens(u):
    if not u:
        return dict.fromkeys(TOKENS)
    use = codex_usage(u)
    return {ours: use[theirs] for ours, theirs in TOKENS.items()}


def _done(rec, problems):
    """Do the steps come to the run's own total? Every difference is said."""
    total, rec["adds_up"] = rec["total"], None
    if total is None:
        problems.append("the run has no total of its own, so the steps could not be checked")
    else:
        rec["adds_up"] = True
        for key, official in total.items():
            ours = sum(s[key] or 0 for s in rec["steps"])
            if official is not None and ours != official:
                rec["adds_up"] = False
                problems.append(f"{key}: the steps come to {ours:,}, the run's own total is {official:,}")
    return {**rec, "problems": problems}


def save(rec, path):
    Path(path).write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return Path(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="What each step of a finished run took, from its saved logs.")
    ap.add_argument("stream", help="the run's saved stream: Claude Code's stream-json, or the events of agy or Codex")
    ap.add_argument("--agy-log", help="agy's log of the conversation, for the clock times")
    ap.add_argument("--server", help="the MCP server's name, for agy's tool names")
    ap.add_argument("--save", help="write the record to this file")
    a = ap.parse_args(argv)
    rec = record(a.stream, agy_log=a.agy_log, server=a.server)
    print(" step  seconds  output  thinking  new input  to cache  from cache  tools")
    show = lambda n: "-" if n is None else f"{n:,}"
    for s in rec["steps"]:
        print(f"{s['step']:5}  {'-' if s['seconds'] is None else format(s['seconds'], '.1f'):>7}  {show(s['output_tokens']):>6}  {show(s['thinking_tokens']):>8}  "
              f"{show(s['new_input_tokens']):>9}  {show(s['cache_write_tokens']):>8}  {show(s['cache_read_tokens']):>10}  {', '.join(t.split('__')[-1] for t in s['tools'])}")
    print(f"{rec['source']}, {rec['model']}: {len(rec['steps'])} steps, {len(rec['summaries'])} summaries, "
          + {True: "they add up to the run's own total", False: "they DON'T add up to the run's own total", None: "no total to check them with"}[rec["adds_up"]])
    for p in rec["problems"]:
        print("-", p)
    if a.save:
        print("saved:", save(rec, a.save))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
