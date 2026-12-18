#!/bin/bash
# archive_results.sh - the results measured under Dynamic Power Savings Mode to results/archive/, the main results/
# keeping only suite clock2 (and its warm-ups), the first measured in OS Control Mode with the file cache warm.
set -eu
cd ~/2gbvram/results
A=archive/2026-12-16-dynamic-power-savings
mkdir -p "$A"
mv bench.db runs.jsonl runs.csv summary.csv raw "$A"/
mkdir raw
python3 - "$A" <<'EOF'
import glob, json, os, shutil, sqlite3, sys
A = sys.argv[1]
old = sqlite3.connect(f"{A}/bench.db")
schema = old.execute("SELECT sql FROM sqlite_master WHERE name = 'runs'").fetchone()[0]
new = sqlite3.connect("bench.db")
new.execute(schema)
keep = ("clock2", "clock2-warmup")
cols = [d[1] for d in old.execute("PRAGMA table_info(runs)")]
rows = old.execute("SELECT * FROM runs WHERE suite IN (?, ?) ORDER BY id", keep).fetchall()
new.executemany(f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows)
new.commit()
n = 0
with open(f"{A}/runs.jsonl") as f, open("runs.jsonl", "w") as g:
    for line in f:
        if json.loads(line).get("suite") in keep:
            g.write(line)
            n += 1
for p in glob.glob(f"{A}/raw/clock2*"):
    shutil.copy2(p, "raw/")
print(len(rows), "rows kept in the main database,", n, "lines in runs.jsonl,", len(os.listdir("raw")), "raw files;",
      old.execute("SELECT count(*) FROM runs").fetchone()[0], "rows in the archive")
EOF
cat > "$A/README.md" <<'EOF'
# Results measured under the iLO's Dynamic Power Savings Mode (16-17 December 2026)

Every run from the first benchmark (16 December 02:33) to 17 December 09:37, when the HPE Power Regulator was in
Dynamic Power Savings Mode (power capping off) and `energy_perf_bias` was 15, under `schedutil` until 16 December 22:35
and `performance` after: bench.db (table runs), runs.jsonl, runs.csv, summary.csv and raw/. Kept for reference; they
are not comparable with the main results/, measured in OS Control Mode with `energy_perf_bias` 0 and `performance`
(from 17 December 09:38). Suite clock (17 December 09:35, the first attempt in the new mode, with the file cache cold
and the models evicting each other) is here too. docs/archive/BENCH-2GB-dynamic-power-savings.md in the repository is
the report as it stood.
EOF
ls; ls "$A"
