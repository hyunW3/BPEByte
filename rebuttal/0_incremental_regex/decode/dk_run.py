"""python dk_run.py <script.py> args...  -- applies decode_kernels when DK=1, then runs the script as __main__."""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("DK", "0") == "1":
    import decode_kernels  # noqa: F401
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
