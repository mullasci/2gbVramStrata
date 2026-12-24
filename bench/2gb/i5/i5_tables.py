"""i5_tables.py [DB] - item 5's tables from bench.db: A1 (suite i5-a1: loading at four contexts, the attention caches in RAM with
a ring on the card, or without one), A3 (i5-a3: the first token of a coding agent's 25,000-token prompt, and of a second question after the same
start) and A3 with the server's warm_start (i5-a3w), three runs each, beside 18 December's runs of Qwen3.6 (q36-a1, q36-a3); and
what the fix of A1's fault was checked with: A1 again (i5-a1-fix), the engine without a ring in three builds (i5-noring: noring.sh)
and with it in two (i5-ring: a1f.sh)."""
import collections, json, os, sqlite3, statistics as st, sys
db = sqlite3.connect(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/2gbvram/results/bench.db"))
NAME = {"Qwen3.6-35B-A3B-UD-Q4_K_M.gguf": "Qwen3.6 UD-Q4_K_M", "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf": "Qwen4 UD-IQ2_XS"}


def lines(suite):
    for (e,) in db.execute("SELECT extra FROM runs WHERE suite = ? ORDER BY id", (suite,)): yield json.loads(e)["line"]


span = lambda v: f"{min(v):,}" if min(v) == max(v) else f"{min(v):,}–{max(v):,}"
a1 = collections.defaultdict(list)
for l in lines("i5-a1"): a1[NAME[l["model"]], l["where"], l["ctx"]].append(l)
for l in lines("i5-a1-fix"):
    if l["where"] == "vram": a1[NAME[l["model"]], "vram, with the fix", l["ctx"]].append(l)
WHERE = {"host": "in RAM, the last 4,096 positions on the card too", "vram": "no ring (`--kv-resident 0`)", "vram, with the fix": "no ring, with the fix"}
old = {(l["where"], l["ctx"]): l for l in lines("q36-a1")}
print("\n### A1\n\n| Model | Caches | Context | Loaded, answered | Load, s | VRAM in use, MiB | RAM (RSS), MiB | 18 December: VRAM / RAM |\n|---|---|---:|---|---|---:|---:|---|")
for (m, w, c), v in a1.items():
    ok = [l for l in v if l.get("answered")]
    o = old.get((w, c)) if m.startswith("Qwen3.6") else None
    ram = span([l["rss_mib"] for l in ok]) if ok else (v[0].get("error") or "").split("strata-fourgbvram: ")[-1]
    print(f"| {m} | {WHERE[w]} | {c:,} | {len(ok)} of {len(v)} | {' / '.join(format(l['load_s'], '.0f') for l in ok) or '–'} | "
          f"{span([l['vram_mib'] for l in ok]) if ok else '–'} | {ram} | " + (f"{o['vram_mib']:,} / {o['rss_mib']:,} |" if o else "– |"))
print("\n### runs during which other programs kept more than one CPU thread busy\n")
for s in ("i5-a1", "i5-a3", "i5-a3w"):
    for l in lines(s):
        if (l.get("others") or 0) > 1: print(s, l["model"], {k: l.get(k) for k in ("run", "where", "ctx", "turn", "step", "load_s", "ttft_s", "others")})
a3 = collections.defaultdict(list)
for s, tag in (("q36-a3", "18 December"), ("i5-a3", "23 December")):
    for l in lines(s): a3[NAME[l["model"]], l["turn"], tag].append(l)
print("\n### A3\n\n| Model, request | Build of | Prompt | From the cache | Read | First token, each run | Mean | Prompt read, tok/s | Decode after it, tok/s |\n|---|---|---:|---:|---:|---|---:|---:|---:|")
for (m, t, tag), v in sorted(a3.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
    n, r = v[0]["prompt_tokens"], v[0]["reused"]
    print(f"| {m}, {'the first' if t == 1 else 'another question'} | {tag} | {n:,} | {r:,} | {n - r:,} | {' / '.join(format(l['ttft_s'], '.1f') for l in v)} s | **{st.mean(l['ttft_s'] for l in v):.1f} s** | "
          f"{st.mean((l['prompt_tokens'] - l['reused']) / l['prompt_ms'] * 1000 for l in v):.1f} | {st.mean(l['decode_tok_s'] for l in v):.1f} |")
a3w, ready = collections.defaultdict(list), collections.defaultdict(list)
for l in lines("i5-a3w"):
    if l.get("step") == "the first request":   # a test begun again replaces the model's earlier one, which had failed
        for d in (a3w, ready): [d.pop(k) for k in list(d) if k[0] == NAME[l["model"]]]
    if "step" in l: (ready if "ready_s" in l else a3w)[NAME[l["model"]], l["step"]].append(l)
print("\n### A3 warm\n\n| Model, request | Prompt | From the pinned start | Read | First token, each run | Mean |\n|---|---:|---:|---:|---|---:|")
for (m, step), v in a3w.items():
    n, r = v[0]["prompt_tokens"], v[0]["reused"]
    print(f"| {m}, {step} | {n:,} | {r:,} | {n - r:,} | {' / '.join(format(l['ttft_s'], '.2f') for l in v)} s | **{st.mean(l['ttft_s'] for l in v):.2f} s** |")
print("\n### A3 warm, the starts\n\n| Model, the server's start | Pinned tokens | RAM and file, MiB | From the start to the pinned prompt, s |\n|---|---:|---:|---|")
for (m, step), v in ready.items(): print(f"| {m}, {step} | {v[0]['pinned_tokens']:,} | {v[0]['pinned_mib']:,} | {' / '.join(str(l['ready_s']) for l in v)} |")
print("\n### A3 warm, the answers\n")
for (m, step), v in a3w.items(): print(m, "|", step, "|", [l["text"][:70] for l in v])

BUILD = {"rf": "before", "i4r": "item 4", "i5f": "with the fix"}   # i4f: a first version of it, which changed short contexts too


def runs(suite):   # (what, build) -> its runs: (exit, decode, the record's extra)
    out = collections.defaultdict(list)
    for test, code, tps, extra in db.execute("SELECT test, exit, tps, extra FROM runs WHERE suite = ? ORDER BY id", (suite,)):
        what, b = test.rsplit("/", 1); out[what, b].append((code, tps, json.loads(extra or "{}")))
    return out


r = runs("i5-noring")
print("\n### Without a ring\n\n| Model | Draft | Context | Prompt | Before section 4.21: read / decode, tok/s | Section 4.21's build | With the fix | Same tokens | Caches on the card / in RAM, with the fix |\n|---|---|---:|---|---|---|---|---|---|")
for what in dict.fromkeys(w for w, _ in r):
    m, c = what.split("/"); ctx, prompt = c.split("-"); d = m.endswith("n"); at = {b: r[what, b][-1] for b in BUILD if (what, b) in r}
    cell = lambda b: "not run" if b not in at else "**does not load**" if at[b][0] else f"{at[b][2].get('prompt_tps') or 0:.1f} / {at[b][1] or 0:.1f}"
    ids = {x[2].get("out_hash") for x in at.values() if x[0] == 0}; x = at.get("i5f", (1, 0, {}))[2]
    print(f"| {'Qwen4' if m.startswith('q4') else 'Qwen3.6'} | {'no' if d else 'yes'} | {int(ctx):,} | {prompt} | {cell('rf')} | {cell('i4r')} | {cell('i5f')} | {'yes' if len(ids) == 1 else 'NO'} | {x.get('dump_kv_vram_mib', 0):.0f} / {x.get('dump_kv_host_mib', 0):.0f} MiB |")
r = runs("i5-ring")
print("\n### With the ring\n\n| Model, prompt | Section 4.21's build: decode, each run | Mean | With the fix | Mean | Prompt read | Same tokens |\n|---|---|---:|---|---:|---|---|")
for what in dict.fromkeys(w for w, _ in r):
    a, b = r[what, "i4r"], r[what, "i4f"]; m, prompt = what.split("/"); mean = lambda v: st.mean(v) if v else float("nan")
    print(f"| {'Qwen4' if m == 'q4' else 'Qwen3.6'}, {prompt} | {' / '.join(format(x[1], '.1f') for x in a)} | {mean([x[1] for x in a]):.1f} | {' / '.join(format(x[1], '.1f') for x in b)} | {mean([x[1] for x in b]):.1f} | "
          f"{mean([x[2]['prompt_tps'] for x in a]):.1f} → {mean([x[2]['prompt_tps'] for x in b]):.1f} | {'yes' if len({x[2].get('out_hash') for x in a + b}) == 1 else 'NO'} |")
