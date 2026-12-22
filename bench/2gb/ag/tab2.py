import json,statistics as S,collections
def L(p): return [json.loads(l) for l in open(p)]
b1=L('ag/b1.jsonl'); R=[b1[i:i+20] for i in range(0,60,20)]
f=lambda x:format(round(x),',')
for t in range(20):
    xs=[r[t] for r in R]
    print("| %d | %s | %s / %s / %s | %s | %.1f s | %.1f |"%(t+1,f(xs[0]['added_tokens']),f(S.mean(x['prompt_tokens'] for x in xs)),f(S.mean(x['reused'] for x in xs)),f(S.mean(x['read'] for x in xs)),
      " / ".join("%.1f"%x['ttft_s'] for x in xs),S.mean(x['ttft_s'] for x in xs),S.mean(x['decode_tok_s'] for x in xs)))
for r in R: print("run read2-20",sum(x['read'] for x in r[1:]),"wait %.0f"%sum(x['ttft_s'] for x in r[1:]))
fl=[x for x in L('ag/f1.jsonl')]
ss=collections.OrderedDict()
for x in fl: ss.setdefault(x['session'],[]).append(x)
for s,v in ss.items():
    later=v[1:]
    print("| %d | %.1f | %d | %s → %s | %.1f s | %s | %s | %.1f → %.1f | %s–%s |"%(s,v[0]['elapsed_min'],len(v),f(v[0]['prompt_tokens']),f(v[-1]['prompt_tokens']),v[0]['ttft_s'],
      ("%.1f / %.1f s"%(S.mean(x['ttft_s'] for x in later),max(x['ttft_s'] for x in later))) if later else "–",
      ("%s / %s"%(f(S.mean(x['read'] for x in later)),f(max(x['read'] for x in later)))) if later else "–",v[0]['decode_tok_s'],v[-1]['decode_tok_s'],f(min(x['rss_mib'] for x in v)),f(max(x['rss_mib'] for x in v))))
bins=collections.defaultdict(list)
for x in fl: bins[min(x['prompt_tokens']//25000,4)].append(x['decode_tok_s'])
print({k*25000:round(S.mean(v),1) for k,v in sorted(bins.items())}, len(fl), max(x['rss_peak_mib'] for x in fl), set(x['vram_mib'] for x in fl), fl[0]['time'], fl[-1]['time'])
