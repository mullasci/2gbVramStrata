#!/bin/bash
# backup.sh USER@HOST FOLDER - the measurements, from the machine with the card to a folder on this one: bench.db, runs.csv,
# summary.csv and runs.jsonl, and in logs.tgz every run's own output, the logs and the answers (no models, no builds, no
# dumps of logits).  Run it after each round of tests.  The new files take the old ones' places only if the database is
# whole and has no fewer rows than the one there.
set -eu
BOX=${1:?user@host} TO=${2:?folder}
mkdir -p "$TO"; NEW=$TO/new; rm -rf "$NEW"; mkdir "$NEW"
ssh -o BatchMode=yes -o ConnectTimeout=15 "$BOX" 'cd ~/2gbvram && t=$(mktemp -d) &&
    python3 -c "import sqlite3, sys; sqlite3.connect(\"results/bench.db\").backup(sqlite3.connect(sys.argv[1]))" $t/bench.db &&
    cp results/runs.csv results/summary.csv results/runs.jsonl $t &&
    find results/raw results/archive agentic ag gate gate-fix gate-20* tlsweep rerun m4f m5 m6 m7 i3 i4 i4r i4w rows i5 copy ck ll sums up dec q3 imat q6 u5 u5x readme rf review \
        \( -name build -o -name src -o -name "?src" -o -name dlsrc -o -name "?build" -o -name dlbuild -o -name llama-new -o -name lsrc -o -name lbuild -o -name models -o -name try -o -name ccache -o -name b-plain -o -name b-tools \) -prune -o -type f -size -4M \
        ! -name "*.f32" ! -name "*.o" ! -name "*.gguf" ! -name "*.db" -print0 | tar czf $t/logs.tgz --null -T - &&
    tar cf - -C $t . && rm -rf $t' | tar xf - -C "$NEW"
cd "$TO"
python - <<'EOP'
import os, sqlite3, sys
def rows(path):
    db = sqlite3.connect(path)
    whole = db.execute("PRAGMA integrity_check").fetchone()[0]
    n, last = db.execute("SELECT count(*), max(time) FROM runs").fetchone()
    db.close()
    return whole, n, last
whole, n, last = rows("new/bench.db")
had = rows("bench.db")[1] if os.path.exists("bench.db") else 0
if whole != "ok" or n < had:
    sys.exit(f"kept the old backup ({had} rows): the new database is {whole}, {n} rows")
for f in sorted(os.listdir("new")):
    os.replace(os.path.join("new", f), f)
os.rmdir("new")
print(f"{n} rows, {n - had} of them new, the last run at {last}")
EOP
ls -la "$TO"
