# Retrieval-side latency (no LLM): 20 covered questions (random.Random(20)), 2 warm-up queries first.
import _paths as P  # repository paths and environment overrides
import sys,json,random,time,asyncio,statistics as S
from _retrieval import *
import numpy as np
d=json.load(open(DS,encoding='utf-8'))
cov=[i for i,it in enumerate(d) if it['answerability_status'] in('Full','Partial')]
sel=sorted(random.Random(20).sample(cov,20))
t0=time.perf_counter(); stores,gg=warmup(); t_load=time.perf_counter()-t0
out={'load_kb_s':t_load,'sel':sel,'graph_rag':[],'vector_only':[]}
async def one(i,s):
    q=build_query(d[i]); r={}
    t=time.perf_counter(); intent=analyze_query(q); r['analyze_s']=time.perf_counter()-t
    t=time.perf_counter()
    h=await (retrieve_all(query=q,intent=intent,stores=stores,global_graph=gg) if s=='graph_rag' else retrieve_chunks_dense(q,stores,k=15))
    r['retrieve_s']=time.perf_counter()-t
    t=time.perf_counter(); rr=rerank_hits(hits=h,query=q,intent=intent,available_videos=list(stores.keys())); r['rerank_s']=time.perf_counter()-t
    t=time.perf_counter(); ev=make_evidence_blocks(hits=rr,stores=stores,budget_tokens=config.MAX_CONTEXT_TOKENS); r['context_s']=time.perf_counter()-t
    r['n_candidates']=len(h); r['total_s']=r['analyze_s']+r['retrieve_s']+r['rerank_s']+r['context_s']; return r
async def main():
    for i in cov[:2]:
        await one(i,'graph_rag'); await one(i,'vector_only')
    for s in ['graph_rag','vector_only']:
        for i in sel: out[s].append(await one(i,s))
asyncio.run(main())
import torch
out['torch_peak_alloc_MiB']=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None
json.dump(out,open(P.WORK/'retrieval_timing.json','w'),indent=1)
for s in ['graph_rag','vector_only']:
    for k in ['retrieve_s','rerank_s','total_s','n_candidates']:
        v=[r[k] for r in out[s]]; print(s,k,'p50',round(float(np.percentile(v,50)),4),'p95',round(float(np.percentile(v,95)),4))
print('load',round(t_load,2),'torch peak MiB',out['torch_peak_alloc_MiB'])
