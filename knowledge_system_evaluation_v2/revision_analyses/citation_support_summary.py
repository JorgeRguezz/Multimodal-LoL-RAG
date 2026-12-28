"""Unblind the citation-support annotations (WORK_DIR/C_out.csv: item, statement_no, verdict, ...) and summarise them."""
import _paths as P  # repository paths and environment overrides
import sys, csv, json, collections
sys.stdout.reconfigure(encoding='utf-8')
O = str(P.WORK) + '/'
key = json.load(open(O + 'C_blind_key.json'))
samp = json.load(open(O + 'C_sample.json'))
rows = []
for r in csv.DictReader(open(O + 'C_out.csv', encoding='utf-8-sig')):
    k = key[r['item']]
    r2 = {'system': k['system'], 'idx': k['idx']}
    r2.update(r)
    rows.append(r2)
items = set(r['item'] for r in rows)
assert len(items) == 60, (len(items), sorted(set(key) - items))
V = ['supported', 'partially', 'not_supported', 'unresolvable']
with open(O + 'C_citation_support.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r['system'], int(r['idx']), int(r['statement_no']))))
out = ["| System | answers sampled (pool) | answers with no citation | cited statements | supported | partially | not supported | unresolvable | supported+partially among resolved |",
       "|---|---|---|---|---|---|---|---|---|"]
summ = {}
for s in ['graph_rag', 'vector_only']:
    rs = [r for r in rows if r['system'] == s]
    c = collections.Counter(r['verdict'] for r in rs)
    assert set(c) <= set(V + ['no_citations']), c
    n = sum(c[v] for v in V)
    res = n - c['unresolvable']
    sp = 100 * (c['supported'] + c['partially']) / res
    summ[s] = dict(c, n=n, resolved=res, sp_resolved=sp, sampled=len(samp[s]['sample_idx']), pool=samp[s]['pool_size'])
    out.append(f"| {s} | {len(samp[s]['sample_idx'])} ({samp[s]['pool_size']}) | {c['no_citations']} | {n} | {c['supported']} ({100*c['supported']/n:.1f}%) | {c['partially']} ({100*c['partially']/n:.1f}%) | {c['not_supported']} ({100*c['not_supported']/n:.1f}%) | {c['unresolvable']} ({100*c['unresolvable']/n:.1f}%) | {sp:.1f}% |")
both = set(samp['graph_rag']['sample_idx']) & set(samp['vector_only']['sample_idx'])
out.append(f"\nQuestions present in both samples: {len(both)}.")
open(O + 'C_summary.md', 'w', encoding='utf-8').write("\n".join(out) + "\n")
json.dump(summ, open(O + 'C_summary.json', 'w'), indent=1)
print("\n".join(out))
