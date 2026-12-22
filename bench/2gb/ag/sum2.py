import json,statistics as S,sys,collections
def L(p): return [json.loads(l) for l in open(p)]
b1=L('ag/b1.jsonl'); runs=[b1[i:i+20] for i in range(0,60,20)]
for r in runs: print('b1 run t1 ttft %.0f, t2-20 ttft mean %.1f, read/s %.1f, decode mean %.2f'%(r[0]['ttft_s'],S.mean(x['ttft_s'] for x in r[1:]),sum(x['read'] for x in r[1:])/sum(x['ttft_s'] for x in r[1:]),S.mean(x['decode_tok_s'] for x in r)))
print('t1 read/s', [round(r[0]['read']/r[0]['ttft_s'],1) for r in runs])
for x in L('ag/b2.jsonl'): print('b2',x['step'],x['prompt_tokens'],x['reused'],x['ttft_s'])
f=L('ag/f1.jsonl'); print('f1 n',len(f), 'keys',list(f[0].keys()))
ss=collections.defaultdict(list)
for x in f:
  if 'session' in x: ss[x['session']].append(x)
for s,v in ss.items(): print('f1 s',s,'turns',len(v),'max prompt',max(x['prompt_tokens'] for x in v),'decode first/last',v[0]['decode_tok_s'],v[-1]['decode_tok_s'],'ttft t1',v[0]['ttft_s'],'mean later', round(S.mean(x['ttft_s'] for x in v[1:]),1) if len(v)>1 else '-','vram',max(x['vram_mib'] for x in v),'rss',max(x['rss_peak_mib'] for x in v))
print([x for x in f if 'session' not in x][:3])
