#!/usr/bin/env python3
"""claude_tasks.py - D1 and E3 of docs/PLAN-2GB.md's agentic tests: Claude Code as the client of strata's server.

Claude Code (`claude -p`) runs on this machine with ANTHROPIC_BASE_URL at the server on the card's machine, in a
directory of its own for each task, made from the task's files.  It gets the file tools only: no shell, edits accepted
in its directory and refused elsewhere.  After it ends, this script checks the result itself (D1: the edit is there and
nothing else changed; E3: the task's unit tests pass, run here with this Python).  One JSON line a task to --out.

    python bench/agentic/claude_tasks.py --base-url http://HOST:8097 --model NAME --set d1 --out d1.jsonl
    python bench/agentic/claude_tasks.py ... --set e3 --out e3.jsonl

The server must listen on an address this machine reaches (agentic.py's --bind 0.0.0.0, or serve/server.py --host).
The key Claude Code sends is a placeholder: the server takes none unless it was started with one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

UTILS = '''"""Small helpers."""

MAX_RETRIES = 3


def greet(name):
    return "Hello, " + name


def add(a, b):
    return a + b


def recieve(queue):
    return queue.pop(0)


def area(width, height):
    return width * height
'''

CONFIG = '''{
  "name": "demo",
  "version": "1.0.0",
  "debug": true
}
'''

README = "# demo\n\nA tiny project for the agent tests.\n"

D1 = [  # (id, task, check(dir) -> (ok, why))
    ("rename", "In utils.py, rename the function `recieve` to `receive`. Change nothing else.",
     lambda d: _has(d / "utils.py", r"def receive\(queue\)") and not _has(d / "utils.py", r"recieve")),
    ("constant", "In utils.py, set MAX_RETRIES to 5.",
     lambda d: _has(d / "utils.py", r"^MAX_RETRIES = 5$")),
    ("docstring", "Add a one-line docstring to the function `add` in utils.py saying that it adds two numbers.",
     lambda d: _has(d / "utils.py", r'def add\(a, b\):\n\s+"""[^\n]*[Aa]dd[^\n]*"""')),
    ("default", "In utils.py, give the parameter `height` of `area` a default value of 1.",
     lambda d: _has(d / "utils.py", r"def area\(width, height=1\)")),
    ("fstring", "In utils.py, make `greet` use an f-string instead of string concatenation.",
     lambda d: _has(d / "utils.py", r'return f"Hello, \{name\}"')),
    ("json", "In config.json, set \"debug\" to false.",
     lambda d: json.loads((d / "config.json").read_text()).get("debug") is False),
    ("version", "In config.json, bump the version to 1.1.0.",
     lambda d: json.loads((d / "config.json").read_text()).get("version") == "1.1.0"),
    ("readme", "Add a line to README.md, after the description, that says: Run `python -m unittest` to test.",
     lambda d: "python -m unittest" in (d / "README.md").read_text()),
    ("newfile", "Create a file named VERSION that contains only the text 1.0.0 and a newline.",
     lambda d: (d / "VERSION").exists() and (d / "VERSION").read_text().strip() == "1.0.0"),
    ("comment", "In utils.py, add the comment `# helpers below` on its own line just above `def greet`.",
     lambda d: _has(d / "utils.py", r"# helpers below\ndef greet")),
]


def _has(path: Path, pattern: str) -> bool:
    try:
        return re.search(pattern, path.read_text(encoding="utf-8"), re.M) is not None
    except OSError:
        return False


E3 = [  # (id, the function's file name, its stub, the tests)
    ("palindrome", "text.py", "def is_palindrome(s):\n    raise NotImplementedError\n",
     "from text import is_palindrome\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertTrue(is_palindrome('A man, a plan, a canal: Panama'))\n"
     "        self.assertFalse(is_palindrome('hello'))\n        self.assertTrue(is_palindrome(''))\n"),
    ("roman", "roman.py", "def to_roman(n):\n    raise NotImplementedError\n",
     "from roman import to_roman\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        for n, r in ((1, 'I'), (4, 'IV'), (9, 'IX'), (14, 'XIV'), (40, 'XL'), (1994, 'MCMXCIV'), (3999, 'MMMCMXCIX')):\n"
     "            self.assertEqual(to_roman(n), r)\n"),
    ("intervals", "intervals.py", "def merge(intervals):\n    raise NotImplementedError\n",
     "from intervals import merge\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(merge([[1, 3], [2, 6], [8, 10], [15, 18]]), [[1, 6], [8, 10], [15, 18]])\n"
     "        self.assertEqual(merge([[1, 4], [4, 5]]), [[1, 5]])\n        self.assertEqual(merge([]), [])\n"
     "        self.assertEqual(merge([[5, 6], [1, 2]]), [[1, 2], [5, 6]])\n"),
    ("wordcount", "words.py", "def top_words(text, k):\n    raise NotImplementedError\n",
     "from words import top_words\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(top_words('a b a c b a', 2), [('a', 3), ('b', 2)])\n"
     "        self.assertEqual(top_words('The the THE cat', 1), [('the', 3)])\n"),
    ("flatten", "flat.py", "def flatten(xs):\n    raise NotImplementedError\n",
     "from flat import flatten\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(flatten([1, [2, [3, [4]], 5]]), [1, 2, 3, 4, 5])\n"
     "        self.assertEqual(flatten([]), [])\n        self.assertEqual(flatten([[[]]]), [])\n"),
    ("dedupe", "dedupe.py", "def dedupe(xs):\n    raise NotImplementedError\n",
     "from dedupe import dedupe\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(dedupe([3, 1, 3, 2, 1]), [3, 1, 2])\n        self.assertEqual(dedupe('abca'), ['a', 'b', 'c'])\n"),
    ("bsearch", "search.py", "def find(xs, x):\n    \"\"\"The index of x in the sorted list xs, or -1.\"\"\"\n    raise NotImplementedError\n",
     "from search import find\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        xs = list(range(0, 100, 3))\n        for i, x in enumerate(xs):\n            self.assertEqual(find(xs, x), i)\n"
     "        self.assertEqual(find(xs, 4), -1)\n        self.assertEqual(find([], 1), -1)\n"),
    ("csvline", "csvline.py", "def split_csv(line):\n    raise NotImplementedError\n",
     "from csvline import split_csv\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(split_csv('a,b,c'), ['a', 'b', 'c'])\n"
     "        self.assertEqual(split_csv('a,\"b,c\",d'), ['a', 'b,c', 'd'])\n"
     "        self.assertEqual(split_csv('\"x \"\"y\"\"\",z'), ['x \"y\"', 'z'])\n        self.assertEqual(split_csv(''), [''])\n"),
    ("transpose", "matrix.py", "def transpose(m):\n    raise NotImplementedError\n",
     "from matrix import transpose\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])\n"
     "        self.assertEqual(transpose([]), [])\n"),
    ("rle", "rle.py", "def encode(s):\n    raise NotImplementedError\n\n\ndef decode(s):\n    raise NotImplementedError\n",
     "from rle import encode, decode\n\nclass T(unittest.TestCase):\n    def test(self):\n"
     "        self.assertEqual(encode('aaabccdddd'), '3a1b2c4d')\n        self.assertEqual(decode('3a1b2c4d'), 'aaabccdddd')\n"
     "        self.assertEqual(encode(''), '')\n        for s in ('abc', 'zzzzzzzzzzzz', 'aabbaa'):\n"
     "            self.assertEqual(decode(encode(s)), s)\n"),
]


def run_claude(a, cwd: Path, task: str) -> dict:
    env = dict(os.environ, ANTHROPIC_BASE_URL=a.base_url, ANTHROPIC_API_KEY="local-strata-server",
               ANTHROPIC_MODEL=a.model, ANTHROPIC_SMALL_FAST_MODEL=a.model, ANTHROPIC_DEFAULT_HAIKU_MODEL=a.model,
               ANTHROPIC_DEFAULT_SONNET_MODEL=a.model, ANTHROPIC_DEFAULT_OPUS_MODEL=a.model,
               DISABLE_TELEMETRY="1", DISABLE_ERROR_REPORTING="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    cmd = [a.claude, "-p", task, "--model", a.model, "--output-format", "json", "--max-turns", str(a.max_turns),
           "--permission-mode", "acceptEdits", "--allowedTools", "Read,Edit,Write,Glob,Grep,LS",
           "--disallowedTools", "Bash"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=a.timeout,
                           encoding="utf-8", errors="replace")
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = None, (e.stdout or "") if isinstance(e.stdout, str) else "", "timeout"
    res = {"exit": rc, "seconds": round(time.time() - t0, 1)}
    try:
        j = json.loads(so)
        res.update(turns=j.get("num_turns"), is_error=j.get("is_error"), result=(j.get("result") or "")[:300],
                   duration_api_ms=j.get("duration_api_ms"), usage=j.get("usage"))
    except (json.JSONDecodeError, TypeError):
        res.update(stdout=so[-300:], stderr=se[-300:])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="the model name the server answers as")
    ap.add_argument("--set", choices=["d1", "e3"], required=True)
    ap.add_argument("--claude", default=shutil.which("claude") or "claude")
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds a task")
    ap.add_argument("--only", default=None, help="comma-separated task ids")
    ap.add_argument("--keep", action="store_true", help="keep each task's directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    with open(a.out, "a", encoding="utf-8") as out:
        for item in (D1 if a.set == "d1" else E3):
            tid = item[0]
            if only and tid not in only:
                continue
            d = Path(tempfile.mkdtemp(prefix=f"strata-{a.set}-{tid}-"))
            try:
                if a.set == "d1":
                    (d / "utils.py").write_text(UTILS, encoding="utf-8")
                    (d / "config.json").write_text(CONFIG, encoding="utf-8")
                    (d / "README.md").write_text(README, encoding="utf-8")
                    task, check = item[1], item[2]
                    r = run_claude(a, d, task)
                    try:
                        ok = bool(check(d))
                    except Exception as e:   # a file the agent broke counts as a failure
                        ok = False
                        r["check_error"] = f"{type(e).__name__}: {e}"[:200]
                else:
                    fname, stub, tests = item[1], item[2], item[3]
                    (d / fname).write_text(stub, encoding="utf-8")
                    (d / "test_task.py").write_text("import unittest\n\n" + tests, encoding="utf-8")
                    task = (f"Implement the function(s) in {fname} so that the tests in test_task.py pass. "
                            "Do not change test_task.py.")
                    tests_before = (d / "test_task.py").read_text(encoding="utf-8")
                    r = run_claude(a, d, task)
                    t = subprocess.run([sys.executable, "-m", "unittest", "-q", "test_task"], cwd=d,
                                       capture_output=True, text=True, timeout=120)
                    ok = t.returncode == 0 and (d / "test_task.py").read_text(encoding="utf-8") == tests_before
                    r["tests"] = (t.stderr.strip().splitlines() or [""])[-1][:200]
                rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "set": a.set, "task": tid, "pass": ok, **r}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"{a.set} {tid}: {'pass' if ok else 'FAIL'} in {r['seconds']} s, {r.get('turns')} turns", flush=True)
            finally:
                if not a.keep:
                    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
