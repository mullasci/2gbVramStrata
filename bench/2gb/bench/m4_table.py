"""m4_table.py DB - suite m4-explore as Markdown: each test's runs, mean, VRAM peak, CPU experts, guesses, prompt rate."""
import json
import sqlite3
import statistics
import sys

c = sqlite3.connect(sys.argv[1])
rows = {}
for t, run, tps, peak, ex, gov in c.execute("SELECT test, run, tps, peak_mib, extra, governor FROM runs "
                                            "WHERE suite = 'm4-explore' ORDER BY id"):
    e = json.loads(ex or "{}")
    rows.setdefault(t, []).append(dict(run=run, tps=tps, peak=peak, cpu=e.get("cpu_experts_ms"), gr=e.get("guessed_right"),
                                       g=e.get("guessed"), pt=e.get("prompt_tps"), h=e.get("out_hash"), gov=gov))
print("| test | governor | decode runs (t/s) | mean | VRAM peak MiB | CPU experts ms/token | guesses right | prompt tok/s | answers alike |")
print("|---|---|---|---:|---:|---|---|---|---|")
for t, rs in rows.items():
    tp = [r["tps"] for r in rs if r["tps"]]
    print(f"| {t} | {rs[0]['gov']} | {' / '.join(f'{x:.2f}' for x in tp)} | {statistics.mean(tp):.2f} | {rs[0]['peak']} | "
          f"{' / '.join(str(r['cpu']) for r in rs)} | {rs[0]['gr']} of {rs[0]['g']} | "
          f"{' / '.join(str(r['pt']) for r in rs)} | {'yes' if len({r['h'] for r in rs}) == 1 else 'NO'} |")
