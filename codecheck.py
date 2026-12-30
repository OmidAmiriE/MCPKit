"""Checking code an agent wrote, before and after it runs: the parts every sandbox needs, standard library only.

Before it runs (instant, nothing started):
    syntax(code)               -> Syntax(line, message, text, caret) or None
    bound_names(tree)          names the code defines anywhere (assignments, defs, imports, arguments, except/match names)
    free_names(tree, known)    {name: first line} for names read but defined nowhere
    looks_dynamic(code)        True when names can appear in ways a static check can't see (exec, globals, import *)
After it failed:
    user_lines(exc)            the lines of the agent's own code in a traceback
    last_frame(exc, filename)  the innermost frame of one file (which helper it broke in, and what that was given)
    signature(fn, name)        "place(r, goal, dist=0)", from the function itself
    returns(source, name)      what a function gives back: "3 values", "a dict with level"
    called(code, line, space)  the functions called on a line, with their signatures
    looked_in(line, key, ds)   which dict a line looked a missing key up in: r in "goal['level'] - r['levl']"
    close(name, pool)          the real names closest to a wrong one (difflib, then names that contain it)
    key_hint(key, what, keys)  "There is no 'x' in what. Close names: ... It has: ..."
    name_hint(name, pool)      "'x' does not exist here. Close names: ..."
    listing(problems)          several problems as one reply

Good feedback names the line, says what is wrong and what to use instead, and reports every problem at once
(Anthropic, "Writing effective tools for agents": errors that steer the agent to the fix).
"""
import ast
import builtins
import re
from collections import namedtuple

# difflib and traceback load when first needed: sandbox workers import this module and should start fast

Syntax = namedtuple("Syntax", "line message text caret")

DYNAMIC = re.compile(r"\b(exec|eval|globals|locals|vars|setattr)\s*\(|import\s+\*")
BUILTINS = frozenset(dir(builtins))


def parse(code, filename="<your code>", feature_version=None):
    """ast.parse with an optional Python version to parse as (e.g. (3, 11) for a program with a Python of its own)."""
    if feature_version is None:
        return ast.parse(code, filename)
    return ast.parse(code, filename, feature_version=feature_version)


def syntax(code, filename="<your code>", feature_version=None):
    """The syntax error, or None. caret is the arrow line under the error ('' when the line is unknown)."""
    try:
        parse(code, filename, feature_version)
    except SyntaxError as e:
        text = (e.text or "").rstrip("\n")
        caret = (" " * max((e.offset or 1) - 1, 0) + "^") if text else ""
        return Syntax(e.lineno, e.msg, text, caret)
    return None


def bound_names(tree):
    """Every name the code defines somewhere: assigned or deleted, def/class, arguments, imports (first part),
    except ... as, global/nonlocal, and match captures. Where it is defined doesn't matter (fewer false alarms)."""
    bound = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound |= set(n.names)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            bound.add(n.rest)
    return bound


def free_names(tree, known=(), builtins_too=True):
    """{name: line} for every name the code reads that is defined nowhere: not in the code, not in known,
    not a builtin. The line is where ast.walk meets it first."""
    bound = bound_names(tree) | set(known) | (BUILTINS if builtins_too else set())
    missing = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
            missing.setdefault(n.id, n.lineno)
    return missing


def looks_dynamic(code):
    return bool(DYNAMIC.search(code))


def user_lines(exc, filename="<your code>"):
    """Line numbers in the agent's own code, outermost first, from the exception's traceback."""
    out, tb = [], exc.__traceback__   # walked by hand: the traceback module is slow to import
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == filename:
            out.append(tb.tb_lineno)
        tb = tb.tb_next
    return out


def last_frame(exc, filename):
    """The innermost frame of the exception that runs code from filename, or None."""
    found, tb = None, exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == filename:
            found = tb.tb_frame
        tb = tb.tb_next
    return found


def signature(fn, name=None):
    """How to call it: "place(r, goal, dist=0)". Read from the function itself (inspect is slow to import); a built-in
    gives the text Python keeps for it, None when there is none (min, max)."""
    code = getattr(fn, "__code__", None)
    if code is None:
        text = getattr(fn, "__text_signature__", None)
        if not text:
            return None
        args = [a.strip() for a in text.strip("()").split(",")]
        return f"{name or fn.__name__}({', '.join(a for a in args if a and a != '/' and not a.startswith('$'))})"
    n, k = code.co_argcount, code.co_kwonlyargcount
    names, defaults, more = list(code.co_varnames[:n]), fn.__defaults__ or (), fn.__kwdefaults__ or {}
    first = n - len(defaults)
    args = [a if i < first else f"{a}={defaults[i - first]!r}" for i, a in enumerate(names)]
    rest = n + k
    if code.co_flags & 0x04:   # *args
        args.append("*" + code.co_varnames[rest])
        rest += 1
    elif k:
        args.append("*")
    args += [f"{a}={more[a]!r}" if a in more else a for a in code.co_varnames[n:n + k]]
    if code.co_flags & 0x08:   # **kwargs
        args.append("**" + code.co_varnames[rest])
    return f"{name or fn.__name__}({', '.join(args)})"


def returns(source, name, limit=60):
    """What the function called name gives back, from its last return: "3 values", "a dict with level, size", or the
    expression as written when it is short. None when that says nothing, such as the name of a variable."""
    try:
        fn = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name][-1]
        inner = {id(x) for f in ast.walk(fn) if f is not fn and isinstance(f, (ast.FunctionDef, ast.Lambda)) for x in ast.walk(f)}
        last = max((n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value and id(n) not in inner), key=lambda n: n.lineno)
        v = last.value
        if isinstance(v, ast.Tuple) and not any(isinstance(e, ast.Starred) for e in v.elts):
            return f"{len(v.elts)} values"
        if isinstance(v, ast.Dict):
            keys = [str(k.value) for k in v.keys if isinstance(k, ast.Constant)]
            return "a dict" + (f" with {', '.join(keys)}" if keys else "") + (" and more" if keys and len(keys) < len(v.keys) else "")
        if isinstance(v, ast.Name):
            return None
        text = ast.unparse(v)
    except (SyntaxError, ValueError, IndexError, RecursionError):
        return None
    return text if len(text) <= limit else None


def called(code, line, space, most=3):
    """[(name, signature)] of the functions the code calls on that line, as written; names not in space, and built-ins
    that don't say how they are called, are left out. A call written over several lines counts on each of them."""
    try:
        calls = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.lineno <= line <= (n.end_lineno or n.lineno)]
    except (SyntaxError, ValueError, RecursionError):
        return []
    out = {}
    for n in sorted(calls, key=lambda n: (n.lineno, n.col_offset)):
        fn = space.get(n.func.id)
        text = signature(fn, n.func.id) if callable(fn) and not isinstance(fn, type) else None
        if text:
            out.setdefault(n.func.id, text)
    return list(out.items())[:most]


def looked_in(line, key, dicts):
    """The name of the dict in which this line of code looked up a key that wasn't there, or None when it can't be told.
    dicts: {name: dict}. Those that have the key are left out; then the one written as name['key'] counts before one
    indexed with a variable, as in name[key], and the leftmost first, which is the order Python tries them in."""
    names = "|".join(re.escape(n) for n, d in dicts.items() if key not in d)
    if not names:
        return None
    for index in (r"""['"]""" + re.escape(str(key)) + r"""['"]""", r"[A-Za-z_]\w*"):
        found = re.search(rf"\b({names})\s*\[\s*{index}\s*\]", line)
        if found:
            return found.group(1)
    return None


_ERROR = re.compile(r"^[\w.]*(Error|Exception|Interrupt|Exit)\b")


def error_line(text):
    """The line of a failure that says what went wrong: the exception's own line, not the hint, the documentation or the
    advice written after it. The last line when none looks like an exception, the first line when there is no traceback."""
    text = str(text)
    lines = [l.strip() for l in re.split(r"\n(?:Hint: |Documentation of |Output before the error)", text)[0].splitlines() if l.strip()]
    if not lines:
        return ""
    for i in range(len(lines) - 1, -1, -1):
        if _ERROR.match(lines[i]):
            if "found before" in lines[i] and i + 1 < len(lines):   # a list of problems: the first one says more
                return f"{lines[i].split(',')[0]}: {lines[i + 1]}"
            return lines[i]
    if len(lines) > 1 and re.match(r"(Not run|Error)\b.*:$", lines[0]):
        return lines[1]
    return lines[-1] if "Traceback" in text else lines[0]


def error_kind(line):
    """The line without its names and numbers: the same mistake made again gives the same text."""
    return re.sub(r"\d+(\.\d+)?", "N", re.sub(r"\"[^\"]*\"|`[^`]*`|'[^'\s]*'", "'…'", line))[:160]


def close(name, pool, n=6, cutoff=0.55, contains=True, limit=8, private=False):
    """The names in pool closest to name: difflib's close matches, then names that contain it (or that it contains)."""
    import difflib
    pool = [str(p) for p in pool if private or not str(p).startswith("_")]
    found = difflib.get_close_matches(str(name), pool, n=n, cutoff=cutoff)
    if contains:
        low = str(name).lower()
        found += [p for p in pool if len(low) > 2 and (low in p.lower() or (len(p) >= 3 and p.lower() in low))]
    return list(dict.fromkeys(found))[:limit]


def key_hint(key, what, keys, show=25):
    """A key that isn't there: the closest keys first, then the keys there are (all of them when there are few)."""
    import difflib
    keys = [str(k) for k in keys]
    if not keys:
        return f"{what} is empty."
    near = difflib.get_close_matches(str(key), keys, n=6, cutoff=0.5) + [k for k in keys if str(key).lower() in k.lower()]
    near = list(dict.fromkeys(near))[:8]
    return (f"There is no {key!r} in {what}." + (f" Close names: {', '.join(near)}." if near else "")
            + (f" It has: {', '.join(keys[:show])}{' ...' if len(keys) > show else ''}." if len(keys) <= show or not near else ""))


def name_hint(name, pool, where="here"):
    near = close(name, pool)
    return f"'{name}' does not exist {where}." + (f" Close names: {', '.join(near)}." if near else "")


def listing(problems, limit=6):
    """One problem as it is; several as a short list, at most limit of them."""
    problems = list(dict.fromkeys(p for p in problems if p))
    if len(problems) <= 1:
        return problems[0] if problems else None
    more = len(problems) - limit
    return (f"{len(problems)} problems, fix them all:\n" + "\n".join("- " + p for p in problems[:limit])
            + (f"\n- ... and {more} more" if more > 0 else ""))
