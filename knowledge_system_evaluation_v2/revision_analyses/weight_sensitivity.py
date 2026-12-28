"""Fusion-weight sensitivity (Table 4): re-ranks the Graph-RAG candidates of every covered question under seven
weight settings and reports MRR, Hit@5, Recall@10/14 and the paired bootstrap CI of the Recall@14 change.
Retrieval only (no LLM). Also times retrieval (p50/p95)."""
import _paths as P  # repository paths and environment overrides
import asyncio
import copy
import json
import time

import numpy as np

from _paths import build_query, config
from knowledge_inference.context_builder import make_evidence_blocks
from knowledge_inference.query_analyzer import analyze_query
from knowledge_inference.reranker import rerank_hits
from knowledge_inference.retrievers import retrieve_all, retrieve_chunks_dense
from knowledge_inference.store_loader import warmup
import retrieval_metrics as rm

data = json.load(open(P.DATASET, encoding="utf-8"))
cov = [d for d in data if d["answerability_status"] in ("Full", "Partial")]
stores, gg = warmup()
print("stores", len(stores), "global nodes", gg.number_of_nodes(), flush=True)


def rank(hits, q, intent, w=None):
    o = (config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH)
    if w:
        config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH = w
    try:
        r = rerank_hits(hits=copy.deepcopy(hits), query=q, intent=intent, available_videos=list(stores.keys()))
        return make_evidence_blocks(hits=r, stores=stores, budget_tokens=config.MAX_CONTEXT_TOKENS)
    finally:
        config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH = o


cache, tg, tv, repro = {}, [], [], 0


async def main():
    global repro
    for d in cov:
        q = build_query(d); intent = analyze_query(q)
        t0 = time.perf_counter(); gh = await retrieve_all(query=q, intent=intent, stores=stores, global_graph=gg); tg.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); vh = await retrieve_chunks_dense(q, stores, k=15); tv.append(time.perf_counter() - t0)
        cache[d["question_id"]] = (q, intent, gh, vh)
        ev = rank(gh, q, intent)
        repro += [e.text if hasattr(e, "text") else None for e in ev][:1] == (d["ablations"]["graph_rag"]["evidence_contexts"] or [None])[:1]


asyncio.run(main())
settings = [("(0.3, 0.3, 0.3)", (0.3, 0.3, 0.3)), ("(0.4, 0.25, 0.25)", (0.4, 0.25, 0.25)), ("(0.5, 0.2, 0.2) orig.", None),
            ("(0.6, 0.15, 0.15)", (0.6, 0.15, 0.15)), ("(0.7, 0.1, 0.1)", (0.7, 0.1, 0.1)), ("(0.5, 0.4, 0.1)", (0.5, 0.4, 0.1)),
            ("(0.5, 0.1, 0.4)", (0.5, 0.1, 0.4))]
rel = {d["question_id"]: rm.rel(d["answerability_details"]) for d in cov}
ids = [i for i in cache if rel[i]]
per = {}
blk = lambda ev: [getattr(e, "text", "") or getattr(e, "content", "") for e in ev]
for name, w in settings:
    per[name] = [rm.metrics(blk(rank(cache[i][2], cache[i][0], cache[i][1], w)), rel[i]) for i in ids]
per["Vector-only"] = [rm.metrics(blk(rank(cache[i][3], cache[i][0], cache[i][1])), rel[i]) for i in ids]
base = np.array([m["R@14"] for m in per["(0.5, 0.2, 0.2) orig."]])
res = {}
for name, P in per.items():
    d = np.array([m["R@14"] for m in P]) - base
    bs = d[np.random.default_rng(42).integers(0, len(d), (10000, len(d)))].mean(1)
    res[name] = {k: float(np.mean([m[k] for m in P])) for k in ("MRR", "Hit@5", "R@10", "R@14")} | {
        "dR14": [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
res["_timing"] = {"graph_p50": float(np.percentile(tg, 50)), "graph_p95": float(np.percentile(tg, 95)),
                  "vector_p50": float(np.percentile(tv, 50)), "vector_p95": float(np.percentile(tv, 95)), "n": len(tg)}
res["_n"] = len(ids)
json.dump(res, open(P.WORK / "weight_sensitivity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
