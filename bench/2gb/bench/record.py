"""record.py - store one benchmark run: a JSON object on stdin goes to ~/2gbvram/results/runs.jsonl (as is) and to
the SQLite table `runs` in ~/2gbvram/results/bench.db (typed columns; whatever has no column goes to `extra`, as JSON).

    echo '{"suite": "fa", "tool": "llama.cpp", "test": "pp512", "run": 1, "exit": 0, "tps": 101.2}' | python3 record.py
"""
import json
import pathlib
import sqlite3
import sys

RESULTS = pathlib.Path.home() / "2gbvram" / "results"
COLUMNS = {   # name -> SQLite type
    "time": "TEXT", "suite": "TEXT", "tool": "TEXT", "test": "TEXT", "run": "INTEGER", "exit": "INTEGER",
    "tps": "REAL", "peak_mib": "INTEGER", "wall_ms": "INTEGER", "threads": "INTEGER", "flash_attn": "TEXT",
    "n_prompt": "INTEGER", "n_gen": "INTEGER", "n_depth": "INTEGER", "governor": "TEXT", "model": "TEXT",
    "args": "TEXT", "error": "TEXT",
}


def connect() -> sqlite3.Connection:
    RESULTS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RESULTS / "bench.db")
    cols = ", ".join(f"{k} {t}" for k, t in COLUMNS.items())
    db.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, {cols}, extra TEXT)")
    return db


def store(rec: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    row = {k: rec.get(k) for k in COLUMNS}
    if isinstance(row["flash_attn"], bool):
        row["flash_attn"] = "on" if row["flash_attn"] else "off"
    extra = {k: v for k, v in rec.items() if k not in COLUMNS}
    db = connect()
    with db:
        db.execute(f"INSERT INTO runs ({', '.join(COLUMNS)}, extra) VALUES ({', '.join('?' * (len(COLUMNS) + 1))})",
                   [*row.values(), json.dumps(extra) if extra else None])
    db.close()


if __name__ == "__main__":
    store(json.loads(sys.stdin.read()))
