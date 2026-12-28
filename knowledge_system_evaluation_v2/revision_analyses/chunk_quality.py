"""Count chunks with degenerate repetitions or leaked VLM reasoning in the answerability candidate pools.
Usage: chunk_quality.py DATASET.json OUT.json"""
import sys, json, re, collections
sys.stdout.reconfigure(encoding='utf-8')
d = json.load(open(sys.argv[1], encoding='utf-8'))
pool = {}
for it in d:
    ev = ((it.get('answerability_details') or {}).get('retrieval') or {}).get('evidence') or []
    for e in ev:
        t = e.get('text') or e.get('content') or ''
        if t:
            pool.setdefault(t[:300], t)
LEAK = re.compile(r"assistant\s*analysis|analysis\s*(We|The user|Need)|\bWe need to (produce|write|summari[sz]e|describe|output|craft)|\bThe user (wants|asks|is asking|requests)|\bLet's (produce|craft|write|summari[sz]e|draft)|\bI need to (produce|write|summari[sz]e)|<\|(channel|start|end|message)\|>|\bWe should (produce|summari[sz]e|write)|\bWe must (produce|write|summari[sz]e)", re.I)
def degenerate(t):
    w = re.findall(r"\w+", t.lower())
    if len(w) < 40:
        return False
    c = collections.Counter(tuple(w[i:i + 8]) for i in range(len(w) - 7))
    if c and max(c.values()) >= 4:
        return True
    lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 25]
    lc = collections.Counter(lines)
    return bool(lc) and max(lc.values()) >= 4
res = {'distinct_chunks': len(pool), 'degenerate': 0, 'leaked': 0, 'either': 0, 'ex_deg': [], 'ex_leak': []}
for k, t in pool.items():
    a, b = degenerate(t), bool(LEAK.search(t))
    res['degenerate'] += a; res['leaked'] += b; res['either'] += (a or b)
    if a and len(res['ex_deg']) < 3: res['ex_deg'].append(t[:300])
    if b and len(res['ex_leak']) < 3:
        m = LEAK.search(t); res['ex_leak'].append(t[max(0, m.start() - 100):m.end() + 150])
json.dump(res, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print({k: v for k, v in res.items() if not k.startswith('ex_')})
