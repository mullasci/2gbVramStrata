"""nolock.py SCRIPT ARGS... - runs a script of item 4 whose caller already holds bench.lock (rows.sh)."""
import fcntl, runpy, sys
fcntl.flock = lambda *_: None
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
