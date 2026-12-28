"""Generate the answers of the retrieval-based systems on the knowledge base in SANITIZED_CACHE_ROOT.

Systems (as in run_inference_ablations.py and run_modality_ablations.py):
  graph_rag   = knowledge_inference.retrievers.retrieve_all
  vector_only = retrieve_chunks_dense(k=15)
  bm25        = BM25Okapi over chunk text, top 15
  asr_only / vision_only = MiniLM over the Transcript / Caption part of each chunk, top 15
Each goes through the unchanged InferenceService._answer_async (rerank, context, gpt-oss-20b F16
generation, refusal-by-threshold, URL injection). No-context baselines (vanilla_base, sota_base) do not
depend on the corpus and are not regenerated.
Only change: the retriever is chosen per call through a contextvar instead of unittest.mock.patch, so
that several questions can be generated concurrently (C72_CONC, default 8).
Output: WORK_DIR/generation.json  {question_id: {system: {answer, evidence_sources, evidence_contexts}}}
"""
import _paths as P  # repository paths and environment overrides
import asyncio
import contextvars
import json
import os
import sys
import time

import numpy as np
from knowledge_inference import retrievers
from knowledge_inference import service as service_mod
from knowledge_inference.service import InferenceService
from knowledge_inference.types import RetrievalHit
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import run_inference_ablations as ria
import run_modality_ablations as rma

SYSTEMS = os.environ.get("C72_SYSTEMS", "graph_rag,vector_only,bm25,asr_only,vision_only").split(",")
OUTF = P.WORK / "generation.json"
CURRENT = contextvars.ContextVar("system")


async def main():
    data = json.load(open(P.DATASET, encoding="utf-8"))
    if os.environ.get("C72_ONLY_COVERED"):
        data = [d for d in data if d.get("answerability_status") in ("Full", "Partial")]
    done = json.load(open(OUTF, encoding="utf-8")) if OUTF.exists() else {}
    svc = InferenceService()
    svc.initialize()
    bm25, chunk_refs = ria.build_bm25_index(svc.stores)

    refs, asr_t, vlm_t = [], [], []
    for store in svc.stores.values():
        for cid, ch in store.chunks_kv.items():
            a, v = rma.split_chunk_text(str(ch.get("content", "")))
            refs.append((store, cid, ch.get("video_segment_id", [])))
            asr_t.append(a)
            vlm_t.append(v)
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    asr_e = model.encode(asr_t, normalize_embeddings=True)
    vlm_e = model.encode(vlm_t, normalize_embeddings=True)

    def top_k(qe, embs, texts, k=15):
        scores = np.dot(embs, qe)
        hits = []
        for i in np.argsort(scores)[::-1][:k]:
            if not texts[i].strip():
                continue
            store, cid, seg = refs[i]
            seg = [seg] if isinstance(seg, str) else seg
            hits.append(RetrievalHit(chunk_id=cid, video_name=store.video_name, source="vector_modality",
                                     chunk_text=texts[i], segment_ids=[str(x) for x in seg],
                                     score_semantic=float(scores[i]), score_entity=0.0, score_graph=0.0))
        return hits[:k]

    real_retrieve_all = retrievers.retrieve_all
    lock = asyncio.Lock()

    async def dispatch(query=None, intent=None, stores=None, global_graph=None, **kw):
        sysname = CURRENT.get()
        async with lock:
            if sysname == "graph_rag":
                return await real_retrieve_all(query=query, intent=intent, stores=stores, global_graph=global_graph)
            if sysname == "vector_only":
                return await retrievers.retrieve_chunks_dense(query, stores, k=15)
            if sysname == "bm25":
                return await ria.retrieve_bm25_mock(query=query, bm25_index=bm25, chunk_refs=chunk_refs)
            qe = model.encode([query], normalize_embeddings=True)[0]
            return top_k(qe, asr_e if sysname == "asr_only" else vlm_e, asr_t if sysname == "asr_only" else vlm_t)

    service_mod.retrieve_all = dispatch
    sem = asyncio.Semaphore(int(os.environ.get("C72_CONC", "8")))
    save_lock = asyncio.Lock()
    t0, n_new = time.time(), 0
    total = len(data) * len(SYSTEMS)

    async def one(item, sysname):
        nonlocal n_new
        qid = item["question_id"]
        if sysname in done.get(qid, {}):
            return
        async with sem:
            CURRENT.set(sysname)
            q = P.build_query(item)
            try:
                res = await svc._answer_async(q)
                rec = {"answer": res.answer, "evidence_sources": ria.evidence_sources(res.evidence),
                       "evidence_contexts": ria.evidence_contexts(res.evidence)}
            except Exception as e:
                rec = {"error": str(e)}
        async with save_lock:
            done.setdefault(qid, {})[sysname] = rec
            n_new += 1
            if n_new % 10 == 0:
                tmp = str(OUTF) + ".tmp"
                json.dump(done, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
                os.replace(tmp, OUTF)
                n_done = sum(len(v) for v in done.values())
                print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{total} ({time.time()-t0:.0f}s)", flush=True)

    # interleave systems so partial results are balanced
    await asyncio.gather(*(one(it, s) for it in data for s in SYSTEMS))
    json.dump(done, open(OUTF, "w", encoding="utf-8"), ensure_ascii=False)
    print("done", sum(len(v) for v in done.values()))


if __name__ == "__main__":
    asyncio.run(main())
