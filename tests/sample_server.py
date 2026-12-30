"""A server with one of everything, for test_server.py.  python sample_server.py [concurrent] [setup_fails]"""
import sys
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from mcpkit import Pins, Registry, Result, StdioServer, ToolError, guard_stdout, progress   # noqa: E402

guard_stdout()   # before anything that prints at import time

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00"
       b"\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class Move(TypedDict, total=False):
    after_seconds: float
    brightness: float


class Limit(Exception):
    pass


tools = Registry("sample", "2", instructions="Test server.")
pins = Pins()
print("printed at import: goes to stderr because of guard_stdout")


@tools.tool()
def set_controls(brightness: float | None = None, contrast: float | None = None, hold_seconds: float | None = None) -> str:
    """Move controls.
        Indented second line."""
    print("a stray print inside a tool")
    return f"brightness={brightness} contrast={contrast} hold={hold_seconds}"


@tools.tool()
def plan_moves(moves: list[Move]) -> str:
    """Queue moves."""
    return "planned " + ",".join(f"{m.get('after_seconds')}:{m.get('brightness')}" for m in moves)


@tools.tool()
def pick(view: Literal["front", "back", "left"], size: Annotated[int, "pixels"] = 256) -> str:
    """Pick a view."""
    return f"{view} {size}"


@tools.tool()
def fail(kind: str = "tool") -> str:
    """Fails on purpose."""
    if kind == "tool":
        raise ToolError("You can't do that here; try pick.")
    if kind == "limit":
        raise Limit("usage limit reached")
    raise RuntimeError("it broke")


@tools.tool()
def picture() -> Result:
    """A picture."""
    return Result("one picture", [PNG])


@tools.tool()
def slow(seconds: float = 1.0) -> str:
    """Takes a while, reporting progress."""
    for i in range(4):
        progress(i, 4, f"step {i}")
        time.sleep(seconds / 4)
    return f"slept {seconds}"


@tools.tool()
def pin(text: str) -> str:
    """Pins a notice."""
    pins.set("n", text)
    return "pinned"


@tools.tool()
def acknowledge() -> str:
    """Acknowledge pinned notices."""
    pins.ack()
    return "ok"


def _child():
    print("printed by a spawned child")


@tools.tool()
def start_process(kind: Literal["popen", "spawn"] = "popen") -> str:
    """Starts a child process that prints to its stdout."""
    import multiprocessing, subprocess
    t0 = time.time()
    if kind == "popen":
        subprocess.run([sys.executable, "-c", "print('printed by a child process')"])
    else:
        p = multiprocessing.get_context("spawn").Process(target=_child)
        p.start()
        p.join()
    return f"{time.time() - t0:.2f}"


def setup():
    if "setup_fails" in sys.argv:
        raise RuntimeError("no GPU")
    tools.add("late", "Added at setup.", {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
              lambda a: f"x={a['x']}")


def pinned(name, args, result):
    if name != "acknowledge":
        result.text = pins.prefix() + result.text


if __name__ == "__main__":
    StdioServer(tools, setup=setup, concurrent="concurrent" in sys.argv, errors={Limit: lambda e: f"Stopped: {e}. End your session now."},
                after_call=[pinned], on_close=lambda: print("closed", file=sys.stderr)).serve()
