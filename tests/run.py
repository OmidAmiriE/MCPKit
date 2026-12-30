"""Runs every test_* function in this folder, with no test framework needed (pytest also works).

    python tests/run.py            all tests
    python tests/run.py server     only files or tests whose name contains "server"
"""
import importlib.util
import sys
import time
import traceback
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))   # the folder that holds the mcpkit package


def main(pattern=""):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")   # a failure may hold characters the console can't show
    passed, failed, skipped = 0, [], []
    t0 = time.time()
    for f in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f"mcpkit_tests.{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod   # type hints written as text are looked up there
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            if pattern and pattern not in name and pattern not in f.stem:
                continue
            try:
                getattr(mod, name)()
                passed += 1
            except unittest.SkipTest as e:
                skipped.append(f"{f.stem}.{name}: {e}")
            except Exception:
                failed.append(f"{f.stem}.{name}")
                print(f"FAIL {f.stem}.{name}\n{traceback.format_exc()}")
    also = f", {len(skipped)} skipped" if skipped else ""
    print(f"{passed} passed, {len(failed)} failed{also} in {time.time() - t0:.1f} s")
    for why in skipped:
        print("  skipped:", why)
    for name in failed:
        print("  failed:", name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
