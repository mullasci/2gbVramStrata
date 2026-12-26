"""ck_tables.py [DIR] - Appendix AC's tables from b3's lines (DIR/b3-before.jsonl and DIR/b3.jsonl, ck.sh's; default ~/2gbvram/ck)."""
import collections, json, os, statistics as st, sys
D = (sys.argv[1:] or [os.path.expanduser("~/2gbvram/ck")])[0]; MODELS = (("Qwen3.6", "Qwen3.6 UD-Q4_K_M"), ("Qwen4", "Qwen4 UD-IQ2_XS"))
STEPS = ("the first request", "another question", "another last message", "a new chat"); L = {}
for when, f in (("before", "b3-before"), ("now", "b3")):
    for d in map(json.loads, open(f"{D}/{f}.jsonl")):
        if "error" in d: print("ERROR", when, d); continue
        m = next(n for k, n in MODELS if d["model"].startswith(k)); L.setdefault((m, when), collections.defaultdict(list))[d["step"]].append(d)
span = lambda v, f: f.format(v[0]) if len(set(map(f.format, v))) == 1 else " / ".join(map(f.format, v))
print("| Model, request | Engine | Prompt | Read | First token, each run | Mean |\n|---|---|---:|---:|---|---:|")
for _, m in MODELS:
    for step in STEPS:
        for when in ("before", "now"):
            r = L.get((m, when), {}).get(step)
            if r: print(f"| {m}, {step} | {when} | {span([x['prompt_tokens'] for x in r], '{:,}')} | {span([x['read'] for x in r], '{:,}')} | {span([x['ttft_s'] for x in r], '{:.2f}')} s | **{st.mean(x['ttft_s'] for x in r):.2f} s** |")
print("\n| Model, the ten turns of tool output | Engine | Tokens read | First token, the ten turns together, each run | Read, tok/s | Decode, tok/s |\n|---|---|---:|---|---:|---:|")
for _, m in MODELS:
    for when in ("before", "now"):
        runs = collections.defaultdict(list)
        for x in L.get((m, when), {}).get("a turn", []): runs[x["run"]].append(x)
        if runs:
            read, s, ms = ([sum(x[k] for x in r) for r in runs.values()] for k in ("read", "ttft_s", "prompt_ms"))
            print(f"| {m} | {when} | {span(read, '{:,}')} | {' / '.join(f'{x:.1f}' for x in s)} s | {1000 * sum(read) / sum(ms):.1f} | {st.mean(x['decode_tok_s'] for r in runs.values() for x in r):.1f} |")
print("\n| Model, after the last request | Engine | RAM (RSS), MiB | VRAM in use, MiB |\n|---|---|---:|---:|")
for _, m in MODELS:
    for when in ("before", "now"):
        r = L.get((m, when), {}).get("memory")
        if r: print(f"| {m} | {when} | {span([x['rss_mib'] for x in r], '{:,}')} | {span([x['vram_mib'] for x in r], '{:,}')} |")
busy = [x for v in L.values() for r in v.values() for x in r if (x.get("others") or 0) >= 0.5]
print(f"\nrequests with another program on half a thread or more: {len(busy)}" + "".join(f"\n  {x['time']} {x['model'][:10]} {x['step']} {x.get('turn', '')}: {x['others']}" for x in busy))
