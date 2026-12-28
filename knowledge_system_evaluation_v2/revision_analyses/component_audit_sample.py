"""Component audit, sampling: sheet 1: 30 chunks sampled (Random(3)) for entity/relation annotation (restricted to
videos outside FIRST_BATCH_KB when it is set); sheet 2: 20 cross-video nodes of the global graph (Random(3))."""
import _paths as P  # repository paths and environment overrides
import sys, json, random, glob, os, networkx as nx
sys.stdout.reconfigure(encoding='utf-8')
C = P.KB
O = str(P.WORK) + '/'
first_batch = P.FIRST_BATCH
idx = []; graphs = {}
for p in sorted(glob.glob(C + 'sanitized_build_cache_*')):
    v = os.path.basename(p)[22:]
    graphs[v] = nx.read_graphml(p + '/graph_chunk_entity_relation_clean.graphml')
    ch = json.load(open(p + '/kv_store_text_chunks.json', encoding='utf-8'))
    for cid, c in ch.items():
        idx.append(dict(video=v, chunk_id=cid, text=c.get('content', ''), new=v not in first_batch))
byid = {e['chunk_id']: e for e in idx}
new = [e for e in idx if e['new']]
SEP = '<SEP>'
samp = random.Random(3).sample(range(len(new)), 30)
lines = []; ne = nr = 0
for k, i in enumerate(samp):
    e = new[i]; g = graphs[e['video']]; cid = e['chunk_id']
    ents = [(n, a) for n, a in g.nodes(data=True) if cid in str(a.get('source_id', '')).split(SEP)]
    rels = [(u, v, a) for u, v, a in g.edges(data=True) if cid in str(a.get('source_id', '')).split(SEP)]
    ne += len(ents); nr += len(rels)
    lines.append(f"##### E{k:02d} | {e['video'][:60]} | {cid} | ents={len(ents)} rels={len(rels)}\nTEXT: {e['text'][:3500]}\nENTITIES:\n" +
                 "\n".join(f"  e{j}. {n} [{a.get('entity_type','')}]: {str(a.get('description',''))[:160]}" for j, (n, a) in enumerate(ents)) +
                 "\nRELATIONS:\n" + "\n".join(f"  r{j}. {u} -> {v}: {str(a.get('description',''))[:160]}" for j, (u, v, a) in enumerate(rels)))
open(O + 'E_sheet1.txt', 'w', encoding='utf-8').write("\n\n".join(lines))
print('new chunks', len(new), 'all', len(idx), 'entities', ne, 'relations', nr)
G = nx.read_graphml(C + 'sanitized_global/graph_AetherNexus.graphml')
cross = []
for n, a in G.nodes(data=True):
    cids = [c for c in str(a.get('source_id', '')).split(SEP) if c]
    vids = sorted(set(byid[c]['video'] for c in cids if c in byid))
    if len(vids) >= 2: cross.append((n, a, vids))
cross.sort(key=lambda x: x[0])
pick = random.Random(3).sample(range(len(cross)), 20)
L = []
for k, j in enumerate(pick):
    n, a, vids = cross[j]
    per = []
    for v in vids:
        gv = graphs[v]; d = gv.nodes[n].get('description', '') if n in gv else '(name variant)'
        per.append(f"  [{v[:50]}{' NEW' if v not in first_batch else ''}] {str(d)[:300]}")
    L.append(f"##### M{k:02d} | {n} | {a.get('entity_type','')} | {len(vids)} videos\n" + "\n".join(per))
open(O + 'E_sheet2.txt', 'w', encoding='utf-8').write("\n\n".join(L))
json.dump(dict(n_chunks=len(idx), n_new_chunks=len(new), chunk_sample=[new[i]['chunk_id'] for i in samp], n_global_nodes=G.number_of_nodes(),
               n_cross=len(cross), cross_sample=[cross[j][0] for j in pick],
               global_videos=len(set(byid[c]['video'] for n, a in G.nodes(data=True) for c in str(a.get('source_id', '')).split(SEP) if c in byid))),
          open(O + 'E_sampling.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('global nodes', G.number_of_nodes(), 'cross-video', len(cross))
