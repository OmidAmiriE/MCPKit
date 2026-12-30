"""The test agents' own sign-in, with a made-up token in a temporary folder. Your saved one is never touched."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from mcpkit import claude_code as cc
from mcpkit import isolation as iso
from mcpkit import signin

MADE_UP = "sk-ant-oat01-" + "MadeUp_0-" * 10


@contextmanager
def empty_place():
    if sys.platform != "win32":
        raise unittest.SkipTest("the token is kept with Windows' encryption")
    was = os.environ.get("MCPKIT_SIGNIN")
    with tempfile.TemporaryDirectory() as d:
        os.environ["MCPKIT_SIGNIN"] = str(Path(d) / "agents")
        try:
            yield Path(d).resolve() / "agents"
        finally:
            os.environ.pop("MCPKIT_SIGNIN") if was is None else os.environ.update(MCPKIT_SIGNIN=was)


def said(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = signin.main(list(args))
    return code, out.getvalue()


def test_the_token_is_kept_encrypted_and_never_shown():
    with empty_place() as place:
        assert "No token" in said("--status")[1] and not place.exists()
        signin.save(f" {MADE_UP[:50]}\r\n{MADE_UP[50:]}\n")   # copied from a narrow window
        assert signin.variables()["CLAUDE_CODE_OAUTH_TOKEN"] == MADE_UP
        kept = [f for f in place.rglob("*") if f.is_file()]
        assert kept and not any(b"MadeUp" in f.read_bytes() for f in kept)
        code, text = said("--status")
        assert code == 0 and "is saved" in text and "MadeUp" not in text
        assert "Removed" in said("--remove")[1] and "none" in said("--remove")[1] and signin.variables() == {}


def test_something_else_is_refused_without_repeating_it():
    with empty_place():
        for wrong in ("", "hello", "sk-ant-api03-" + "x" * 90, MADE_UP[:40], MADE_UP + "!"):
            try:
                signin.save(wrong)
            except ValueError as e:
                assert not wrong or wrong not in str(e)
            else:
                raise AssertionError("it was saved")
        assert not signin.saved()


def test_only_a_launcher_that_asks_gets_it():
    with empty_place() as place:
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in cc.environment({}, own_signin=True)   # none saved: your login, as before
        signin.save(MADE_UP)
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in cc.environment({})   # agy, and projects that don't use it
        env = cc.environment({"CLAUDE_CONFIG_DIR": "yours"}, own_signin=True, allow=("git", "files"))
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == MADE_UP and env["CLAUDE_CONFIG_DIR"] == str(place / "setup")
        for extra in signin.FROM_YOUR_SETUP:   # these come from your own setup folder
            assert "CLAUDE_CODE_OAUTH_TOKEN" not in cc.environment({}, own_signin=True, allow=(extra,)), extra


def test_the_report_says_which_login_and_never_the_token():
    with empty_place() as place:
        signin.save(MADE_UP)
        for own in (True, False):
            g = iso.Guard(servers=["x"])
            with g.saving_requests(cc.environment({}, own_signin=own)):
                pass
            assert g.report()["own_signin"] is own and "MadeUp" not in str(g.report()) + str(vars(g))
            assert g.setup == (str(place / "setup") if own else None)
