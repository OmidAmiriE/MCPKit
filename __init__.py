"""mcpkit: the low-level MCP and agent-harness pieces for giving a model tools, running it and testing it.

Standard library only (Pillow is used for shrinking pictures when asked). Python 3.10+.

    from mcpkit import Registry, Result, ToolError, StdioServer
    from mcpkit import codecheck, claude_code, events, local_loop

Each part loads when first used, so a small process (a sandbox worker that only needs codecheck) starts fast.
"""
import importlib

__version__ = "0.2.0"

_WHERE = {
    "registry": ["CallLog", "Pins", "Registry", "Result", "Tool", "ToolError", "as_result", "clip", "image_block"],
    "schema": ["check_object", "close_names", "did_you_mean", "function_schema", "schema_for"],
    "server": ["SUPPORTED", "StdioServer", "guard_stdout", "private_stdin", "progress"],
}
_NAME_TO_MODULE = {name: mod for mod, names in _WHERE.items() for name in names}
__all__ = sorted(_NAME_TO_MODULE) + ["__version__"]


def __getattr__(name):
    mod = _NAME_TO_MODULE.get(name)
    if mod is None:
        raise AttributeError(f"module 'mcpkit' has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
