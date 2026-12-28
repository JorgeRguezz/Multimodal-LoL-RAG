"""Claim-level answerability (claim_evidence_v3, GPT-OSS-20B judge) on the knowledge base in SANITIZED_CACHE_ROOT.

Same code (evaluate_answerability.evaluate_entry) and parameters as phase_1_2_3_4_scripts. Two changes:
  * the claims already stored in the dataset are reused (same text and search_query), so a change of
    corpus changes only the evidence, not the claim decomposition;
  * questions run concurrently (C72_CONC, default 8) against an 8-slot llama-server.
Output: WORK_DIR/answerability.json (resumable).
"""
import _paths as P  # repository paths and environment overrides
import argparse
import asyncio
import json
import os
import sys
import time

import evaluate_answerability as ea
from knowledge_inference.service import InferenceService

OUTF = P.WORK / "answerability.json"


def stored_claims(entry):
    det = entry.get("answerability_details") or {}
    cl = [{"claim_id": c["claim_id"], "text": c["text"], "search_query": c.get("search_query", c["text"])}
          for c in det.get("claims", [])]
    meta = det.get("claim_decomposition") or {"requires_review": False, "review_reason": ""}
    return cl, {"requires_review": bool(meta.get("requires_review")), "review_reason": meta.get("review_reason", "")}


async def main():
    args = argparse.Namespace(input=P.DATASET, sample_size=0, seed=42, candidate_pool_size=50, initial_judge_k=20,
                              bm25_k=30, evidence_batch_size=5, consolidation_k=10,
                              consolidation_char_budget=30000, include_details=True)
    data = json.load(open(P.DATASET, encoding="utf-8"))
    global OUTF
    if os.environ.get("C72_SAMPLE"):  # pilot: random subset, separate output file
        import random
        idx = sorted(random.Random(1).sample(range(len(data)), int(os.environ["C72_SAMPLE"])))
        data = [data[i] for i in idx]
        OUTF = P.WORK / f"answerability_sample{len(data)}.json"
    done = {}
    if OUTF.exists():
        done = {r["question_id"]: r for r in json.load(open(OUTF, encoding="utf-8")) if "answerability_status" in r}
    svc = InferenceService()
    svc.initialize()
    bm25, refs = ea.build_bm25_index(svc.stores)
    by_question = {ea.build_question(d): stored_claims(d) for d in data}

    async def decompose(question, gold):
        return by_question[question]

    ea.decompose_claims = decompose
    retr_lock = asyncio.Lock()
    orig_pool = ea.collect_candidate_pool

    async def pool(*a, **k):
        async with retr_lock:  # retrieval is fast; keep it serial to avoid shared-state surprises
            return await orig_pool(*a, **k)

    ea.collect_candidate_pool = pool
    sem = asyncio.Semaphore(int(os.environ.get("C72_CONC", "8")))
    save_lock = asyncio.Lock()
    t0 = time.time()

    async def one(i, entry):
        if entry["question_id"] in done:
            return
        async with sem:
            try:
                res = await ea.evaluate_entry(entry, i, svc, bm25, refs, args)
            except Exception as e:  # keep going; record the error
                res = {**entry, "answerability_error": str(e)}
        res = {k: v for k, v in res.items() if k != "ablations"}
        async with save_lock:
            done[entry["question_id"]] = res
            if len(done) % 5 == 0 or len(done) == len(data):
                ordered = [done[d["question_id"]] for d in data if d["question_id"] in done]
                tmp = str(OUTF) + ".tmp"
                json.dump(ordered, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
                os.replace(tmp, OUTF)
                print(f"[{time.strftime('%H:%M:%S')}] {len(done)}/{len(data)} ({time.time()-t0:.0f}s)", flush=True)

    await asyncio.gather(*(one(i, d) for i, d in enumerate(data)))
    ordered = [done[d["question_id"]] for d in data if d["question_id"] in done]
    json.dump(ordered, open(OUTF, "w", encoding="utf-8"), ensure_ascii=False)
    print("done", len(ordered))


if __name__ == "__main__":
    asyncio.run(main())
