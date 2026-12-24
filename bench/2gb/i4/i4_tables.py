"""i4_tables.py [DB] - the tables of docs/BENCH-2GB.md's Appendix X from bench.db: decode from saved sessions with and without
the draft (suite i4: sess.py run), a turn's new text (i4-turn: sess.py turn), short prompts (i4-short), p2 without the draft
(i4-plain), the other Qwen4 files (i4-others) and whole long prompts (i4-long, against i3-long's runs of the build before).
A test's three runs are runs 1 to 3, but where STAND_IN names one that found part of the model's file on the disk: its fourth
run takes that one's place.  Qwen4's with its draft are runs 5 to 7, after the last change, to the head ring.  Both: i4d.sh."""
import collections, json, os, sqlite3, statistics as st, sys

db = sqlite3.connect(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/2gbvram/results/bench.db"))
NAMES = {"q4": "Qwen4", "q36": "Qwen3.6", "q36-q4km": "Qwen3.6 UD-Q4_K_M", "q36-q2kxl": "Qwen3.6 UD-Q2_K_XL"}
LENGTH = {"a32000": "31,960", "a64000": "63,960", "a120000": "119,960", "32k": "31,960", "64k": "63,960", "120k": "119,960", "4k": "4,096"}
STAND_IN = {"i4": {"q36/a64000/rf": 3}, "i4-turn": {"q36/a32000/i4": 1, "q36/a64000/i4": 2},
            "i4-short": {f"q4/{p}/{b}": 1 for p in ("p1", "p2", "p3", "c3", "plong") for b in ("rf", "i4")},
            "i4-plain": {"q4/p2/rf": 1, "q4/p2/i4": 1}}


def runs(suite, field="tps"):
    """test -> its three runs, each (value, extra, peak); a number recorded twice: the later"""
    rows = collections.defaultdict(dict)
    for test, run, tps, peak, extra in db.execute("SELECT test, run, tps, peak_mib, extra FROM runs WHERE suite = ? AND exit = 0 ORDER BY id", (suite,)):
        d = json.loads(extra or "{}")
        rows[test][run] = (tps if field == "tps" else d.get(field), d, peak)
    out = {}
    for test, r in rows.items():
        numbers, bad = [n for n in (1, 2, 3) if n in r], STAND_IN.get(suite, {}).get(test)
        if bad and 4 in r: numbers = [4 if n == bad else n for n in numbers]
        if test.startswith("q4/") and suite in ("i4", "i4-short"):   # i4d.sh
            later = rows.get(test + "r" if test.endswith("/i4") else test, {})
            if all(n in later for n in (5, 6, 7)): r, numbers = later, [5, 6, 7]
        if numbers: out[test] = [r[n] for n in numbers]
    return out


def cell(rs, digits=1):
    return " / ".join(f"{r[0]:.{digits}f}" for r in rs)


mean = lambda rs: st.mean(r[0] for r in rs)
decode, turn, short = runs("i4"), runs("i4-turn", "prompt_tps"), runs("i4-short")
print("\n### signs of a disturbed run in the runs below: from the disk over 200 MiB, or more than one CPU thread busy with other programs\n")
for suite in ("i4", "i4-turn", "i4-short", "i4-plain", "i4-others", "i4-long"):
    for t, rs in runs(suite).items():
        for i, (_, d, _) in enumerate(rs, 1):
            if (d.get("disk_mib") or 0) > 200 or (d.get("others") or 0) > 1: print(f"{suite} {t}, the {i}. of its runs: {d.get('disk_mib')} MiB, {d.get('others')} threads")
print("\n### decode at depth, tok/s\n\n| Model, tokens in the context | Draft | Before, each run | Mean | After, each run | Mean | | Guesses right, after | Peak VRAM, before → after |\n|---|---|---|---:|---|---:|---:|---:|---|")
for m in ("q4", "q36"):
    for p in ("a32000", "a64000", "a120000"):
        for tag, draft in ((m, "yes"), (m + "n", "no")):
            b, a = decode.get(f"{tag}/{p}/rf"), decode.get(f"{tag}/{p}/i4")
            if not a or not b: continue
            right = f"{a[-1][1]['guessed_right']} of {a[-1][1]['guessed']}" if draft == "yes" else "–"
            print(f"| {NAMES[m]}, {LENGTH[p]} | {draft} | {cell(b)} | {mean(b):.1f} | {cell(a)} | **{mean(a):.1f}** | {mean(a) / mean(b):.2f}× | {right} | {max(r[2] for r in b):,} → {max(r[2] for r in a):,} MiB |")
print("\n### p2 without the draft, tok/s\n\n| Model | Before, each run | Mean | After, each run | Mean | Same tokens | Peak VRAM, before → after |\n|---|---|---:|---|---:|---|---|")
plain = runs("i4-plain")
for m in ("q4", "q36-q4km", "q36-q2kxl"):
    b, a = plain.get(f"{m}/p2/rf"), plain.get(f"{m}/p2/i4")
    if a and b: print(f"| {NAMES[m]} | {cell(b)} | {mean(b):.1f} | {cell(a)} | **{mean(a):.1f}** | {'yes' if len({r[1].get('out_hash') for r in a + b}) == 1 else 'no'} | {max(r[2] for r in b):,} → {max(r[2] for r in a):,} MiB |")
print("\n### the other Qwen4 files\n\n| File, `--dense-type q5_k` | Prompt | Prompt read, tok/s | Decode, tok/s | Guesses right | Peak VRAM |\n|---|---|---:|---:|---:|---:|")
for t, r in runs("i4-others").items():
    x = r[-1]; name, p = t[3:].split("/")
    if p != "warm": print(f"| {name} | {p} | {float(x[1].get('prompt_tps') or 0):.1f} | {x[0]:.1f} | {x[1].get('guessed_right')} of {x[1].get('guessed')} | {x[2]:,} MiB |")
print("\n### the same answers\n")
for t in sorted(decode):
    if t.endswith(("/rf", "/i4")): print(t, "as read:", [r[1].get("as_read") for r in decode[t]], "ids:", sorted({r[1].get("ids_sha") for r in decode[t]}))
print("\n### a turn's new text, tok/s\n\n| Model, tokens before it | Before, each run | Mean | After, each run | Mean | |\n|---|---|---:|---|---:|---:|")
for m in ("q4", "q36"):
    for p in ("a32000", "a64000", "a120000"):
        b, a = turn.get(f"{m}/{p}/rf"), turn.get(f"{m}/{p}/i4")
        if a and b: print(f"| {NAMES[m]}, {LENGTH[p]} | {cell(b)} | {mean(b):.1f} | {cell(a)} | **{mean(a):.1f}** | {mean(a) / mean(b):.2f}× |")
print("\n### short prompts and plong\n\n| Model, prompt | Decode before, each run | Mean | After, each run | Mean | | Prompt read, before → after | Same tokens | Peak VRAM |\n|---|---|---:|---|---:|---:|---|---|---|")
for m in ("q4", "q36-q4km", "q36-q2kxl"):
    for p in ("p1", "p2", "p3", "c3", "plong"):
        b, a = short.get(f"{m}/{p}/rf"), short.get(f"{m}/{p}/i4")
        if not a or not b: continue
        pt = lambda rs: st.mean(float(r[1]["prompt_tps"]) for r in rs if r[1].get("prompt_tps"))
        ids = lambda rs: {r[1].get("out_hash") for r in rs}
        print(f"| {NAMES[m]}, {p} | {cell(b)} | {mean(b):.1f} | {cell(a)} | **{mean(a):.1f}** | {mean(a) / mean(b):.2f}× | {pt(b):.1f} → {pt(a):.1f} | {'yes' if ids(a) == ids(b) and len(ids(a)) == 1 else 'no'} | {max(r[2] for r in b):,} → {max(r[2] for r in a):,} MiB |")
old, new = runs("i3-long", "prompt_tps"), runs("i4-long", "prompt_tps")
print("\n### whole prompts, tok/s\n\n| Model, prompt | Before, each run | Mean | After, each run | Mean | | Time |\n|---|---|---:|---|---:|---:|---|")
for m in ("q4", "q36"):
    for n in ("4k", "32k", "64k", "120k"):
        b = next((v for k, v in old.items() if k in (f"{m}-new-{n}", f"{m}/{n}/new", f"{m}-{n}/new")), None)
        a = next((v for k, v in new.items() if k in (f"{m}-new-{n}", f"{m}/{n}/new", f"{m}-{n}/new")), None)
        if not a or not b: continue
        t = {"4k": 4096, "32k": 31960, "64k": 63960, "120k": 119960}[n]
        print(f"| {NAMES[m]}, {LENGTH[n]} | {cell(b)} | {mean(b):.1f} | {cell(a)} | **{mean(a):.1f}** | {mean(a) / mean(b):.2f}× | {t / mean(b) / 60:.1f} → {t / mean(a) / 60:.1f} min |")
