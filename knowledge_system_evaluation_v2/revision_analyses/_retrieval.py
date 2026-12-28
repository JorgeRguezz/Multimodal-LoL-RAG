"""Retrieval helpers shared by the latency measurements: the inference modules of the evaluated system and a
re-ranking function that can temporarily override the fused-score weights."""
import copy
import json  # noqa: F401
import _paths as P
from _paths import build_query, config  # noqa: F401
from knowledge_inference.store_loader import warmup  # noqa: F401
from knowledge_inference.retrievers import retrieve_all, retrieve_chunks_dense  # noqa: F401
from knowledge_inference.reranker import rerank_hits
from knowledge_inference.query_analyzer import analyze_query  # noqa: F401
from knowledge_inference.context_builder import make_evidence_blocks

DS = str(P.DATASET)


def rank(hits, query, intent, stores, w=None):
    old = (config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH)
    if w:
        config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH = w
    try:
        r = rerank_hits(hits=copy.deepcopy(hits), query=query, intent=intent, available_videos=list(stores.keys()))
        return make_evidence_blocks(hits=r, stores=stores, budget_tokens=config.MAX_CONTEXT_TOKENS)
    finally:
        config.W_SEMANTIC, config.W_ENTITY, config.W_GRAPH = old
