"""report_tables.py BENCH_DB - the morning report's tables from the night's runs, as Markdown on stdout.

Every table shows each run, not only the mean.  Derived columns are labelled as such: the host's read rate a decode
implies is the tokens/s times the routed experts' bytes a token, an estimate (uniform routing assumed, so the same
312.6 MiB for every token; llama.cpp keeps every routed expert on the CPU).
"""
import json
import sqlite3
import statistics
import sys

EXPERT_MIB_PER_TOKEN = 312.6   # Qwen3.6 UD-Q2_K_XL: 10,002 MiB of routed experts / (40 layers x 256) x 8 used x 40
db = sqlite3.connect(sys.argv[1])
db.row_factory = sqlite3.Row


def runs(suite, tool=None):
    q = "SELECT * FROM runs WHERE suite = ?" + (" AND tool = ?" if tool else "") + " ORDER BY id"
    out = []
    for r in db.execute(q, (suite, tool) if tool else (suite,)):
        d = dict(r)
        d.update(json.loads(d.pop("extra") or "{}"))
        out.append(d)
    return out


def group(rs, *keys):
    g = {}
    for r in rs:
        g.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    for v in g.values():
        v.sort(key=lambda r: (r["run"], r["id"]))
    return g


def ok(r):
    return r["exit"] == 0 and r.get("tps") is not None


def cells(rs, field="tps", fmt="{:.2f}"):
    return " / ".join(fmt.format(r[field]) if ok(r) and r.get(field) is not None else f"fail({r['exit']})" for r in rs)


def stats(rs, field="tps"):
    v = [r[field] for r in rs if ok(r) and r.get(field) is not None]
    if not v:
        return None, "-", "-"
    m = statistics.mean(v)
    return m, f"{m:.2f}", f"{(max(v) - min(v)) / m * 100:.1f}%"


def pct(a, b):
    return f"{(b - a) / a * 100:+.1f}%" if a and b else "-"


print("## 1. llama.cpp, flash attention off against on (suite fa, micro-batch 128, 10 threads)\n")
fa = group(runs("fa"), "test", "flash_attn")
tests = list(dict.fromkeys(k[0] for k in fa))
print("| test | FA | runs (t/s) | mean | spread | peak VRAM MiB | on vs off |")
print("|---|---|---|---:|---:|---|---:|")
for t in tests:
    m_off = stats(fa.get((t, "off"), []))[0]
    for f in ("off", "on"):
        rs = fa.get((t, f), [])
        if not rs:
            continue
        m, ms, sp = stats(rs)
        peaks = ", ".join(str(r["peak_mib"]) for r in rs)
        print(f"| {t} | {f} | {cells(rs)} | {ms} | {sp} | {peaks} | {pct(m_off, m) if f == 'on' else ''} |")

print("\n## 2. strata-fourgbvram, the M1 baseline (suite m1, 10 threads)\n")
m1 = group(runs("m1"), "test")
print("| test | decode runs (t/s) | mean | spread | prompt t/s (each run) | guesses right | experts in VRAM | "
      "expert use from VRAM | peak VRAM MiB | answers alike |")
print("|---|---|---:|---:|---|---|---:|---|---|---|")
for (t,), rs in m1.items():
    m, ms, sp = stats(rs)
    guesses = ", ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in rs)
    cached = ", ".join(str(int(r["dump_cached_experts"])) if r.get("dump_cached_experts") is not None else "-"
                       for r in rs)
    from_vram = ", ".join(f"{r['experts_vram_pct']:.1f}%" if r.get("experts_vram_pct") is not None else "-" for r in rs)
    hashes = {r.get("out_hash") for r in rs if ok(r)}
    alike = "yes" if len(hashes) == 1 else f"no ({len(hashes)} answers)"
    print(f"| {t} | {cells(rs)} | {ms} | {sp} | {cells(rs, 'prompt_tps', '{:.1f}')} | {guesses} | {cached} | "
          f"{from_vram} | {', '.join(str(r['peak_mib']) for r in rs)} | {alike} |")

print("\n### Draft against no draft, same prompt: do the answers agree?\n")
by_prompt = {}
for (t,), rs in m1.items():
    p, cfg = t.split("/", 1)
    by_prompt.setdefault(p, {})[cfg] = rs
for p, cfgs in by_prompt.items():
    if "draft-w2" in cfgs and "no-draft" in cfgs:
        a = next((r.get("out_tokens") for r in cfgs["draft-w2"] if ok(r)), None)
        b = next((r.get("out_tokens") for r in cfgs["no-draft"] if ok(r)), None)
        if a and b:
            a, b = a.split(","), b.split(",")
            same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"- {p}: the first {same} of {min(len(a), len(b))} tokens agree")

print("\n## 3. Threads (suites threads and threads-low)\n")
th = runs("threads") + runs("threads-low")
NS = sorted({r["threads"] for r in th if r.get("threads")})
print("### llama.cpp\n")
g = group([r for r in th if r["tool"] == "llama.cpp"], "test", "threads")
tests = list(dict.fromkeys(k[0] for k in g))
print("| test | threads | runs (t/s) | mean | spread | vs 10 threads | implied host read GB/s (estimate) |")
print("|---|---:|---|---:|---:|---:|---:|")
for t in tests:
    base = stats(g.get((t, 10), []))[0]
    for n in NS:
        rs = g.get((t, n), [])
        if not rs:
            continue
        m, ms, sp = stats(rs)
        gbs = f"{m * EXPERT_MIB_PER_TOKEN * 1048576 / 1e9:.1f}" if m and t.startswith("tg") else ""
        print(f"| {t} | {n} | {cells(rs)} | {ms} | {sp} | {pct(base, m) if n != 10 else '='} | {gbs} |")
print("\n### strata-fourgbvram (MTP draft, window 2)\n")
g = group([r for r in th if r["tool"] == "strata-fourgbvram"], "test", "threads")
tests = list(dict.fromkeys(k[0] for k in g))
print("| test | threads | decode runs (t/s) | mean | spread | vs 10 threads | CPU experts ms/token (each run) | "
      "implied host read GB/s (estimate) |")
print("|---|---:|---|---:|---:|---:|---|---:|")
for t in tests:
    base = stats(g.get((t, 10), []))[0]
    for n in NS:
        rs = g.get((t, n), [])
        if not rs:
            continue
        m, ms, sp = stats(rs)
        cpu = [r for r in rs if ok(r) and r.get("cpu_experts_ms")]
        cpu_ms = ", ".join(f"{r['cpu_experts_ms']:.1f}" for r in cpu)
        gbs = statistics.mean(EXPERT_MIB_PER_TOKEN * (1 - r["experts_vram_pct"] / 100) * 1048576 / 1e9
                              / (r["cpu_experts_ms"] / 1000) for r in cpu) if cpu else None
        print(f"| {t} | {n} | {cells(rs)} | {ms} | {sp} | {pct(base, m) if n != 10 else '='} | {cpu_ms} | "
              f"{gbs:.1f} |" if gbs else "|")
print("\n### Host read bandwidth (host_bw, 4 GiB buffer)\n")
g = group([r for r in th if r["tool"] == "host_bw"], "threads")
print("| threads | runs (GB/s) | mean | spread |")
print("|---:|---|---:|---:|")
for (n,), rs in sorted(g.items()):
    m, ms, sp = stats(rs)
    print(f"| {n} | {cells(rs, fmt='{:.1f}')} | {ms} | {sp} |")

print("\n## 4. The first attempt: llama.cpp's default micro-batch of 512 (suite fa-ub512)\n")
g = group(runs("fa-ub512"), "test")
print("| test | runs | exits | first error |")
print("|---|---:|---|---|")
for (t,), rs in g.items():
    errs = [r.get("error") for r in rs if r.get("error")]
    err = (errs[0] or "")[:90] if errs else ""
    if err.startswith("JSONDecodeError"):
        err = "no result; llama-bench: error: failed to create context"
    print(f"| {t} | {len(rs)} | {', '.join(str(r['exit']) for r in rs)} | {err} |")


def agree(a, b):
    a, b = a.split(","), b.split(",")
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))), min(len(a), len(b))


pa = group(runs("parity"), "test")
if pa:
    print("\n## 5. Draft against no draft with every routed expert on the CPU (suite parity, M0 build, 10 threads, "
          "--no-gpu-experts --reproducible)\n")
    print("| test | decode runs (t/s) | mean | spread | guesses right | CPU experts ms/token | peak VRAM MiB | "
          "answers alike | answer |")
    print("|---|---|---:|---:|---|---|---|---|---|")
    for (t,), rs in pa.items():
        m, ms, sp = stats(rs)
        guesses = ", ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in rs)
        cpu = ", ".join(f"{r['cpu_experts_ms']:.1f}" for r in rs if ok(r) and r.get("cpu_experts_ms"))
        hashes = {r.get("out_hash") for r in rs if ok(r)}
        alike = "yes" if len(hashes) == 1 else f"no ({len(hashes)} answers)"
        print(f"| {t} | {cells(rs)} | {ms} | {sp} | {guesses} | {cpu} | {', '.join(str(r['peak_mib']) for r in rs)} | "
              f"{alike} | {', '.join(sorted(h for h in hashes if h))} |")
    print()
    for p in dict.fromkeys(t.split("/")[0] for (t,) in pa):
        a = [r.get("out_tokens") for r in pa.get((f"{p}/draft-w2",), []) if ok(r)]
        b = [r.get("out_tokens") for r in pa.get((f"{p}/no-draft",), []) if ok(r)]
        if a and b:
            same, n = agree(a[0], b[0])
            print(f"- {p}: draft and no draft agree on {same} of {n} tokens" + (" (the whole answer)" if same == n else ""))

rv = group(runs("reserve"), "test")
if rv:
    print("\n## 6. The reserve floor (suite reserve, the build with the 64 MiB floor, MTP draft window 2, 10 threads)\n")
    print("| test | reserve MiB | decode runs (t/s) | mean | spread | vs 256 | prompt t/s (each run) | experts in VRAM | "
          "expert use from VRAM | swapped in | free after load MiB | peak VRAM MiB | guesses right |")
    print("|---|---:|---|---:|---:|---:|---|---:|---|---|---:|---|---|")
    order = sorted(rv, key=lambda k: (k[0].split("/")[0], -int(k[0].split("/r")[1])))
    for (t,) in order:
        rs = rv[(t,)]
        p, r_ = t.split("/r")
        m, ms, sp = stats(rs)
        base = stats(rv.get((f"{p}/r256",), []))[0]
        cached = ", ".join(str(int(r["dump_cached_experts"])) if r.get("dump_cached_experts") is not None else "-"
                           for r in rs)
        from_vram = ", ".join(f"{r['experts_vram_pct']:.1f}%" if r.get("experts_vram_pct") is not None else "-"
                              for r in rs)
        swapped = ", ".join(str(r.get("swapped", "-")) for r in rs)
        free = ", ".join(f"{r['dump_free_mib']:.0f}" if r.get("dump_free_mib") is not None else "-" for r in rs)
        guesses = ", ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in rs)
        print(f"| {p} | {r_} | {cells(rs)} | {ms} | {sp} | {pct(base, m) if r_ != '256' else '='} | "
              f"{cells(rs, 'prompt_tps', '{:.1f}')} | {cached} | {from_vram} | {swapped} | {free} | "
              f"{', '.join(str(r['peak_mib']) for r in rs)} | {guesses} |")

ca = group(runs("cache"), "test")
if ca:
    print("\n## 7. What the expert cache on the card is worth (suite cache, M0 build, 10 threads)\n")
    print("| test | decode runs (t/s) | mean | spread | vs cache-on | prompt t/s (each run) | experts in VRAM | "
          "expert use from VRAM | CPU experts ms/token | router wait ms/token | guesses right | peak VRAM MiB |")
    print("|---|---|---:|---:|---:|---|---:|---|---|---|---|---|")
    for (t,), rs in ca.items():
        p, cfg = t.split("/", 1)
        m, ms, sp = stats(rs)
        base = stats(ca.get((f"{p}/cache-on",), []))[0]
        cached = ", ".join(str(int(r["dump_cached_experts"])) if r.get("dump_cached_experts") is not None else "-"
                           for r in rs)
        from_vram = ", ".join(f"{r['experts_vram_pct']:.1f}%" if r.get("experts_vram_pct") is not None else "-"
                              for r in rs)
        cpu = ", ".join(f"{r['cpu_experts_ms']:.1f}" for r in rs if ok(r) and r.get("cpu_experts_ms") is not None)
        wait = ", ".join(f"{r['router_wait_ms']:.1f}" for r in rs if ok(r) and r.get("router_wait_ms") is not None)
        guesses = ", ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in rs)
        print(f"| {t} | {cells(rs)} | {ms} | {sp} | {pct(base, m) if cfg != 'cache-on' else '='} | "
              f"{cells(rs, 'prompt_tps', '{:.1f}')} | {cached} | {from_vram} | {cpu} | {wait} | {guesses} | "
              f"{', '.join(str(r['peak_mib']) for r in rs)} |")
