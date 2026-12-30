"""A server that meets odd messages, or whose setup or tool exits, still answers."""
import sys
import tempfile
from pathlib import Path

from mcpkit.client import ServerError, StdioClient

ROOT = str(Path(__file__).resolve().parents[2])
SAMPLE = str(Path(__file__).with_name("sample_server.py"))


def test_params_that_are_not_an_object():
    with StdioClient([sys.executable, SAMPLE], timeout=8) as c:
        assert c.request("tools/call", [1], raw=True)["error"]["code"] == -32602
        c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": [1]}})
        assert c.tools()


def test_setup_and_tools_that_exit():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.py"
        f.write_text("import sys\nsys.path.insert(0, sys.argv[1])\nfrom mcpkit import Registry\nr = Registry('s')\n"
                     "@r.tool()\ndef leave() -> str:\n    'Exits.'\n    sys.exit('bye')\n"
                     "def setup():\n    if sys.argv[2] == 'exit': raise SystemExit('no hints file')\nr.run(setup=setup)\n", encoding="utf-8")
        with StdioClient([sys.executable, str(f), ROOT, "exit"], timeout=8) as c:
            try:
                c.tools()
            except ServerError as exc:
                assert "no hints file" in str(exc)
            else:
                raise AssertionError("no error")
        with StdioClient([sys.executable, str(f), ROOT, "run"], timeout=8) as c:
            assert "bye" in c.text(c.call("leave")) and c.call("leave")["isError"]
