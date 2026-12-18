"""fix_hostbw2.py - night3.sh recorded host_bw "at 2 threads" from the last line of `OMP_NUM_THREADS=2 ./host_bw 4`,
but host_bw always measures 1, 2 and 4 threads (and half and all of OMP_NUM_THREADS), so that last line was 4
threads.  Those three rows of suite threads-low get threads 4 and a note, in bench.db and in runs.jsonl."""
import json
import pathlib
import sqlite3

R = pathlib.Path.home() / "2gbvram" / "results"
NOTE = ("recorded as 2 threads: host_bw always measures 1, 2 and 4 threads, and night3.sh kept its last line, "
        "which was 4 threads")
db = sqlite3.connect(R / "bench.db")
with db:
    rows = db.execute("SELECT id, extra FROM runs WHERE suite = 'threads-low' AND tool = 'host_bw' AND threads = 2 "
                      "AND (extra IS NULL OR extra NOT LIKE '%recorded as 2 threads%')").fetchall()
    for i, extra in rows:
        x = json.loads(extra or "{}")
        x["note"] = NOTE
        db.execute("UPDATE runs SET threads = 4, extra = ? WHERE id = ?", (json.dumps(x), i))
print(f"bench.db: {len(rows)} rows relabelled")
lines, n = [], 0
for line in (R / "runs.jsonl").read_text(encoding="utf-8").splitlines():
    rec = json.loads(line)
    if rec.get("suite") == "threads-low" and rec.get("tool") == "host_bw" and rec.get("threads") == 2 \
            and "note" not in rec:
        rec["threads"], rec["note"] = 4, NOTE
        line, n = json.dumps(rec), n + 1
    lines.append(line)
(R / "runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"runs.jsonl: {n} lines relabelled")
