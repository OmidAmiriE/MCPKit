"""The stdio server driven by the official MCP client (the `mcp` package, version 2 or newer), so a protocol mistake
shows up here before Claude Code finds it. That client checks every message against the protocol's own types.
Skipped when the package isn't installed. No model is used."""
import asyncio
import os
import sys
import unittest
import warnings
from pathlib import Path

from mcpkit.server import SUPPORTED

try:
    from mcp import Client, MCPError, StdioServerParameters, stdio_client
    from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS
except ImportError as e:
    Client, MISSING = None, str(e)

SAMPLE = str(Path(__file__).with_name("sample_server.py"))
TOOLS = {"set_controls", "plan_moves", "pick", "fail", "picture", "slow", "pin", "acknowledge", "start_process", "late"}


def drive(use, *flags, mode="auto"):
    """Runs `await use(client)` on a fresh sample server; anything sent that the client can't read is a failure."""
    if Client is None:
        raise unittest.SkipTest(f"the official MCP client is not installed ({MISSING})")
    unreadable = []

    async def seen(message):
        if isinstance(message, Exception):
            unreadable.append(message)

    async def main():
        with open(os.devnull, "w") as quiet:   # the sample server's own prints
            transport = stdio_client(StdioServerParameters(command=sys.executable, args=[SAMPLE, *flags]), errlog=quiet)
            async with Client(transport, mode=mode, message_handler=seen, read_timeout_seconds=30) as c:
                await use(c)

    asyncio.run(asyncio.wait_for(main(), 60))
    assert not unreadable, unreadable


def text(result):
    return "".join(b.text for b in result.content if b.type == "text")


def test_connects_both_ways_and_lists_valid_tools():
    async def use(c):
        assert c.protocol_version == SUPPORTED[0] and c.instructions == "Test server."
        assert (c.server_info.name, c.server_info.version) == ("sample", "2")
        assert c.server_capabilities.tools is not None and c.server_capabilities.resources is None
        with warnings.catch_warnings():   # newer protocols drop ping; ours still answers it
            warnings.simplefilter("ignore")
            await c.send_ping()
        tools = (await c.list_tools()).tools
        assert {t.name for t in tools} == TOOLS and all(t.description for t in tools)
        from jsonschema import Draft202012Validator   # comes with the mcp package; the protocol's default dialect
        for t in tools:
            assert t.input_schema["type"] == "object", t.name
            Draft202012Validator.check_schema(t.input_schema)
    drive(use, mode="auto")     # asks for the newest protocol first, then falls back to the handshake
    drive(use, mode="legacy")   # the handshake straight away


def test_every_version_we_offer_is_one_the_client_knows():
    async def use(c):
        pass
    drive(use)   # skips when the package is missing
    assert set(SUPPORTED) <= set(HANDSHAKE_PROTOCOL_VERSIONS), (SUPPORTED, HANDSHAKE_PROTOCOL_VERSIONS)


def test_calls_errors_and_pictures():
    async def use(c):
        r = await c.call_tool("set_controls", {"brightness": 0.1})
        assert not r.is_error and text(r) == "brightness=0.1 contrast=None hold=None"
        assert text(await c.call_tool("plan_moves", {"moves": [{"after_seconds": 1, "brightness": 0.1}]})) == "planned 1:0.1"
        assert text(await c.call_tool("acknowledge")) == "ok"   # no arguments at all
        # a tool's own error, a crash, wrong arguments and an unknown tool are results the model can read
        for name, args, says in (("fail", {}, "try pick"), ("fail", {"kind": "crash"}, "it broke"),
                                 ("pick", {"view": "frnt"}, "Did you mean front?"), ("late", {}, "x is missing"),
                                 ("pik", {}, "Did you mean pick")):
            r = await c.call_tool(name, args)
            assert r.is_error and says in text(r), (name, args, text(r))
        r = await c.call_tool("picture")
        assert [b.type for b in r.content] == ["text", "image"] and r.content[1].mime_type == "image/png"
        assert not r.is_error and text(r) == "one picture"
        # a child process that prints must not reach the client
        assert not (await c.call_tool("start_process", {"kind": "popen"})).is_error
    drive(use)


def test_progress_reaches_the_client():
    async def use(c):
        steps = []

        async def on_progress(done, total, message):
            steps.append((done, total, message))
        assert text(await c.call_tool("slow", {"seconds": 0.4}, progress_callback=on_progress)) == "slept 0.4"
        assert steps == [(i, 4, f"step {i}") for i in range(4)], steps
    drive(use)


def test_a_call_the_client_gives_up_on_leaves_the_server_usable():
    async def use(c):
        try:
            await c.call_tool("slow", {"seconds": 1.0}, read_timeout_seconds=0.2)
            assert False, "should have timed out"
        except MCPError as e:
            assert "imed out" in str(e), e
        assert text(await c.call_tool("pick", {"view": "left"})) == "left 256"
    drive(use)


def test_calls_at_the_same_time_get_their_own_answers():
    async def use(c):
        got = await asyncio.gather(c.call_tool("slow", {"seconds": 0.4}),
                                   *(c.call_tool("pick", {"view": "back", "size": n}) for n in range(5)))
        assert [text(r) for r in got] == ["slept 0.4"] + [f"back {n}" for n in range(5)]
    drive(use)
    drive(use, "concurrent")


def test_unknown_method_and_failed_setup_are_protocol_errors():
    async def unknown(c):
        try:
            await c.list_resources()
            assert False, "resources/list should fail"
        except MCPError as e:
            assert e.code == -32601, e
    drive(unknown)

    async def broken(c):
        try:
            await c.list_tools()
            assert False, "tools/list should fail"
        except MCPError as e:
            assert e.code == -32603 and "no GPU" in str(e), e
        r = await c.call_tool("pick", {"view": "front"})
        assert r.is_error and "could not start" in text(r)
    drive(broken, "setup_fails")
