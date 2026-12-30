"""What went wrong with the tools in a saved run, so the tools can be made easier to use. Reads files only.

    python review.py <run folder or file> [more runs] [--tools names.json] [--words review.json]

Reads the common stream format (events.py, Claude Code's stream) and
agents/<id>/chat.jsonl, and lists: calls and failures per tool, mistakes made more than once, a call repeated
unchanged right after it failed, calls whose answer was already known, refused arguments, tools never used, and what
the agent itself wrote about the tools (debrief.md).

A project's own words go in a review.json next to its copy of the kit (or named with --words). All of it is optional,
and added to what is known here:

    {"failed": "^Oven failed|Taste test: FAIL\\n- ([^\\n]+)", "streams": ["bake.jsonl"],
     "feedback": ["NOTES_TO_US.md"], "waits": ["let_rise"]}

failed: a regular expression for results that mean failure (a group in it is the line to show). streams: more names of
saved conversations. feedback: more files where the agent wrote about the tools. waits: more tools that are meant to
be called again."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):   # run as a file: python review.py <run>
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mcpkit.codecheck import error_line, error_kind
else:
    from .codecheck import error_line, error_kind

STREAMS = ("ai_transcript.jsonl", "stream.jsonl")
FEEDBACK = ("debrief.md",)
FAILED = re.compile(r"^(Error\b|Not run\b|Server error|That tool failed|\w*Error: |Traceback)|there is no such argument")
REFUSED = re.compile(r"[^\n]*(?:there is no such argument|no tool called|did you mean)[^\n]*", re.I)
SAID = re.compile(r"missing|\bslow\b|confus|unclear|would help|hard to|failed silently|limit|\blag|no way to|wish|should (?:be|have|report|say)", re.I)
MOVES_TIME = ("wait",)   # calls meant to be made again
WORDS = Path(__file__).resolve().parent.parent / "review.json"


def words(path=None):
    """The project's own words (see the module doc): of this file, or of the review.json next to the kit if there is one."""
    if path is None and not WORDS.is_file():
        return {}
    return json.loads(Path(path or WORDS).read_text(encoding="utf-8-sig"))


def _text(content):
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def _args(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a or {}


def _lines(path):
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if isinstance(x, dict):
            yield x


def read(path):
    """(calls, tool names offered) of one file. A call: {name, args, result, error}; result None when none was saved."""
    calls, by_id, waiting, offered = [], {}, [], []
    for x in _lines(path):
        if "role" in x and "type" not in x:   # chat.jsonl: results follow their calls in order
            if x["role"] == "assistant":
                waiting = [{"name": c.get("name"), "args": _args(c.get("args")), "result": None, "error": False} for c in x.get("calls") or []]
                calls += waiting
            elif x["role"] == "tool" and waiting:
                waiting.pop(0)["result"] = x.get("text") or ""
            continue
        if x.get("type") == "system" and x.get("tools"):
            offered = [str(t).split("__")[-1] for t in x["tools"] if str(t).startswith("mcp__")]
        content = (x.get("message") or {}).get("content") if isinstance(x.get("message"), dict) else None
        for b in content if isinstance(content, list) else []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                c = {"name": str(b.get("name")).split("__")[-1], "args": _args(b.get("input")), "result": None, "error": False}
                calls.append(c)
                by_id[b.get("id")] = c
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in by_id:
                by_id[b["tool_use_id"]].update(result=_text(b.get("content")), error=bool(b.get("is_error")))
    return calls, offered


def failed(c, more=None):
    text = (c["result"] or "")[:1500]
    return c["error"] or bool(FAILED.search(text) or more and re.search(more, text))


def review(calls, offered=(), words=None):
    """The findings as a dict; report() writes them out."""
    words = words or {}
    more, waits = words.get("failed"), MOVES_TIME + tuple(words.get("waits") or ())
    tools, mistakes = defaultdict(lambda: [0, 0]), defaultdict(list)
    refused, again, known, seen, prev = Counter(), Counter(), Counter(), {}, None
    for c in calls:
        bad, key = failed(c, more), c["name"] + json.dumps(c["args"], sort_keys=True, default=str)
        tools[c["name"]][0] += 1
        if bad:
            tools[c["name"]][1] += 1
            shown = [g for m in (re.finditer(more, c["result"] or "") if more else ()) for g in m.groups() if g]
            line = shown[0] if shown else error_line(c["result"] or "")
            mistakes[(c["name"], error_kind(line))].append(line)
            for m in REFUSED.findall(c["result"] or "")[:3]:
                if "argument" in m or "no tool called" in m:
                    refused[f"{c['name']}: {m.strip()[:200]}"] += 1
        if prev and prev[0] == key and prev[1]:
            again[c["name"]] += 1
        elif not bad and seen.get(key) == c["result"] and c["result"] and c["name"] not in waits:
            known[c["name"]] += 1
        seen[key] = c["result"]
        prev = (key, bad)
    return {"calls": len(calls), "tools": {k: tuple(v) for k, v in tools.items()},
            "mistakes": sorted(((len(v), k[0], v[0]) for k, v in mistakes.items() if len(v) > 1), key=lambda x: -x[0]),
            "once": sum(1 for v in mistakes.values() if len(v) == 1), "refused": refused.most_common(10),
            "again": again.most_common(), "known": known.most_common(), "no_result": sum(1 for c in calls if c["result"] is None),
            "unused": sorted(set(offered) - set(tools))}


def feedback(folder, words=None):
    out = []
    for name in FEEDBACK + tuple((words or {}).get("feedback") or ()):
        f = Path(folder) / name
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="replace")
            out += [s.strip(" -*#") for s in re.split(r"(?<=[.!?])\s+|\n+", text) if SAID.search(s) and len(s.strip()) > 25]
    return out[:12]


def files_of(run, words=None):
    p, names = Path(run), STREAMS + tuple((words or {}).get("streams") or ())
    if p.is_file():
        return [p]
    streams = [p / n for n in names if (p / n).is_file()]
    return streams or sorted(p.glob("agents/*/chat.jsonl"))


def report(run, offered=(), words=None):
    files = files_of(run, words)
    if not files:
        names = STREAMS + tuple((words or {}).get("streams") or ())
        return f"{run}: no saved conversation here (looked for {', '.join(names)} and agents/*/chat.jsonl)."
    calls, names = [], list(offered)
    for f in files:
        c, n = read(f)
        calls += c
        names += n
    r = review(calls, names, words)
    bad = sum(v[1] for v in r["tools"].values())
    out = [f"# {Path(run).name}: {r['calls']} calls, {bad} failed", "", "Calls per tool (failed):"]
    out += [f"  {n}: {a}" + (f" ({b})" if b else "") for n, (a, b) in sorted(r["tools"].items(), key=lambda kv: (-kv[1][1], -kv[1][0]))]

    def part(title, rows):
        if rows:
            out.extend(["", title] + [f"  {x}" for x in rows])
    part("Mistakes made more than once:", [f"{n}x {tool}: {line[:220]}" for n, tool, line in r["mistakes"]])
    part("Refused arguments:", [f"{n}x {t}" for t, n in r["refused"]])
    part("Made again unchanged right after failing:", [f"{n}x {t}" for t, n in r["again"]])
    part("Asked again with the same answer:", [f"{n}x {t}" for t, n in r["known"]])
    part("Never used:", [", ".join(r["unused"])] if r["unused"] else [])
    part("What the agent wrote about the tools:", [s[:300] for s in (feedback(run, words) if Path(run).is_dir() else [])])
    if r["no_result"]:
        part("Note:", [f"{r['no_result']} call(s) have no saved result."])
    return "\n".join(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    offered = []
    if "--tools" in argv:   # a JSON list of names, or of OpenAI / MCP tool dicts
        i = argv.index("--tools")
        if i + 1 >= len(argv):
            print("--tools needs a file")
            return 2
        offered = [t if isinstance(t, str) else (t.get("function") or t).get("name") for t in json.loads(Path(argv[i + 1]).read_text(encoding="utf-8"))]
        del argv[i:i + 2]
    own = None
    if "--words" in argv:
        i = argv.index("--words")
        if i + 1 >= len(argv):
            print("--words needs a file")
            return 2
        own = argv[i + 1]
        del argv[i:i + 2]
    if not argv:
        print(__doc__)
        return 2
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    own = words(own)
    print("\n\n".join(report(a, offered, own) for a in argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
