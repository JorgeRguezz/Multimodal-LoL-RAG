"""Evidence-retrieval metrics (MRR, Hit@5, R@5/10/14) on covered questions.
Relevant chunks = chunks cited by 'supported' claims in the answerability details. The ranked evidence list is
the generation's evidence_contexts; each context is matched to a relevant chunk by text."""
import _paths as P  # repository paths and environment overrides
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
norm = lambda s: re.sub(r"\s+", " ", s or "").strip()


def rel(det):
    m = {e["evidence_id"]: e for e in det["retrieval"]["evidence"]}
    return {m[e]["chunk_id"]: norm(m[e]["text"])[:200] for c in det["claims"] if c["status"] == "supported"
            for e in c["supporting_evidence_ids"] if e in m}


def metrics(contexts, R):
    ctx = [norm(c) for c in contexts]
    pos = {cid: next((k for k, c in enumerate(ctx) if p and p in c), None) for cid, p in R.items()}
    first = [k for k in pos.values() if k is not None]
    hits = sorted(first)
    out = {"MRR": 1 / (hits[0] + 1) if hits else 0.0, "Hit@5": float(bool(hits) and hits[0] < 5)}
    for K in (5, 10, 14):
        out[f"R@{K}"] = sum(1 for k in first if k < K) / len(R)
    return out


def boot(x):
    x = np.asarray(x); m = x[np.random.default_rng(42).integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def run(items, get_ctx, systems=("graph_rag", "vector_only", "bm25", "asr_only", "vision_only")):
    res = {}
    for s in systems:
        P = []
        for it in items:
            R = rel(it["answerability_details"])
            if R:
                P.append(metrics(get_ctx(it["question_id"], s), R))
        res[s] = {k: float(np.mean([p[k] for p in P])) for k in P[0]} | {"n": len(P), "_r14": [p["R@14"] for p in P]}
    d = np.array(res["vector_only"]["_r14"]) - np.array(res["graph_rag"]["_r14"])
    lo, hi = boot(d)
    for s in res:
        res[s].pop("_r14")
    res["dR@14_vector_minus_graph"] = [float(d.mean()), float(lo), float(hi)]
    return res


if __name__ == "__main__":
    data = json.load(open(P.DATASET, encoding="utf-8"))
    st = {d["question_id"]: d for d in data}
    cov = [d for d in data if d.get("answerability_status") in ("Full", "Partial")]
    out = {"covered": run(cov, lambda q, s: st[q]["ablations"][s].get("evidence_contexts") or [])}
    json.dump(out, open(P.WORK / "retrieval_metrics.json", "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps({s: ({m: round(x, 3) for m, x in r.items()} if isinstance(r, dict) else [round(x, 3) for x in r]) for s, r in v.items()}))
