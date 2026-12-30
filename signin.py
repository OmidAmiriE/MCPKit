"""A sign-in of their own for test agents, so Claude Code doesn't tell them your email address.

Claude Code takes the address from the account entry in its setup folder (yours is ~/.claude and ~/.claude.json) and has no
switch for it. A test agent can get another setup folder, which holds no account, and a token instead of your login:

    claude setup-token          makes the token. Run it in a window of your own, never in a chat: it works like a password
    python signin.py            asks for the token and saves it. Nothing shows while you paste
    python signin.py --status   is one saved? (it is never shown)
    python signin.py --remove   forget it here. To make it worthless, revoke it on claude.ai too

It is kept in ~/.test-agents (MCPKIT_SIGNIN names another folder), encrypted by Windows so only your Windows user can read it.
A launcher asks for it with claude_code.environment(own_signin=True). Without a saved token that changes nothing.
"""
import ctypes
import getpass
import os
import re
import sys
import time
from pathlib import Path

# What these extras give comes from your own setup folder, so an agent that may have one of them is started with your login.
FROM_YOUR_SETUP = {"settings", "commands", "connectors", "memory", "notes", "hooks"}
_TOKEN = re.compile(r"sk-ant-oat\d+-[A-Za-z0-9_\-]{60,}")


def folder():
    return Path(os.environ.get("MCPKIT_SIGNIN") or Path.home() / ".test-agents").resolve()


def _file():
    return folder() / "token.bin"


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def _windows(name, data):
    """CryptProtectData or CryptUnprotectData: Windows' own encryption, with a key that belongs to your Windows user."""
    if sys.platform != "win32":
        raise OSError("the token can only be saved on Windows")
    given, made = _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char))), _Blob()
    if not getattr(ctypes.windll.crypt32, name)(ctypes.byref(given), None, None, None, None, 1, ctypes.byref(made)):   # 1: never ask
        raise OSError(f"Windows could not {'read' if 'Un' in name else 'encrypt'} the saved token")
    try:
        return ctypes.string_at(made.data, made.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(made.data, ctypes.c_void_p))


def save(token):
    token = re.sub(r"\s+", "", token)
    if not _TOKEN.fullmatch(token):   # never say what was given
        raise ValueError("That is not a whole token of 'claude setup-token' (it starts with sk-ant-oat). Nothing was saved.")
    folder().mkdir(parents=True, exist_ok=True)
    _file().write_bytes(_windows("CryptProtectData", token.encode()))


def saved():
    return _file().is_file()


def remove():
    """True if there was one. The setup folder stays: it holds the conversations of the test agents."""
    was = saved()
    _file().unlink(missing_ok=True)
    return was


def variables(allow=()):
    """What a test agent's environment gets: {} without a saved token, or when it may have something of your own setup."""
    if not saved() or FROM_YOUR_SETUP & set(allow):
        return {}
    setup = folder() / "setup"
    setup.mkdir(exist_ok=True)
    return {"CLAUDE_CONFIG_DIR": str(setup), "CLAUDE_CODE_OAUTH_TOKEN": _windows("CryptUnprotectData", _file().read_bytes()).decode()}


def used(env):
    """Does this environment have the sign-in of the test agents?"""
    return bool(env) and env.get("CLAUDE_CONFIG_DIR") == str(folder() / "setup")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args == ["--status"]:
        print("A token is saved: test agents have a sign-in of their own." if saved() else "No token is saved: test agents use your login.")
        return 0
    if args == ["--remove"]:
        print("Removed here. Revoke it on claude.ai too, or it keeps working." if remove() else "There was none.")
        return 0
    if args:
        print(__doc__)
        return 2
    if not sys.stdin.isatty():
        print("Run this in a PowerShell window of your own, so the token doesn't pass through a chat or a file.")
        return 2
    token = getpass.getpass("Paste the token and press Enter (nothing shows): ")
    import msvcrt
    time.sleep(0.3)
    while msvcrt.kbhit():   # copied from a narrow window, it comes in more than one line
        token += getpass.getpass("")
        time.sleep(0.3)
    try:
        save(token)
    except (ValueError, OSError) as why:
        print(why)
        return 1
    print("Saved. Test agents now have a sign-in of their own.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
