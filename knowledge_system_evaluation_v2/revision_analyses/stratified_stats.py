"""Stratified analyses (local only, no API):
tiers, question types, strata, evidence quantity/diversity, refusal symmetry, refusal/MRR CIs, ASR/Vision retrieval,
frames with champion prediction, review flags. Paired bootstrap, 10,000 resamples, seed 42.
Question types are read from QTYPE_LABELS (CSV files with columns idx,type written by question_types_prepare.py
and the LLM annotator)."""
import _paths as P  # repository paths and environment overrides
import collections
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KB = P.KB
data = json.load(open(P.DATASET, encoding="utf-8"))
types = {}
for f in glob.glob(os.environ.get("QTYPE_LABELS", str(P.WORK / "A_out_batch*.csv"))):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        types[int(r["idx"])] = r["type"]
assert len(types) == 493
R = {}


def boot(d):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(42).integers(0, len(d), (10000, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(d)]


A = lambda d, s, k: d["ablations"][s].get(k)
mean = lambda ds, s, k: float(np.mean([float(A(d, s, k)) for d in ds if A(d, s, k) is not None])) if ds else None
diff = lambda ds, k: boot([float(A(d, "graph_rag", k)) - float(A(d, "vector_only", k)) for d in ds
                           if A(d, "graph_rag", k) is not None and A(d, "vector_only", k) is not None])
cov = [d for d in data if d["answerability_status"] in ("Full", "Partial")]

# tiers
R["tiers"] = {t: {"n": len(ds), **{s: {"corr": mean(ds, s, "correctness_score"), "faith": mean(ds, s, "faithfulness"),
                                         "refusal": mean(ds, s, "is_refusal")} for s in ("graph_rag", "vector_only")}}
              for t in ("Full", "Partial", "None") for ds in [[d for d in data if d["answerability_status"] == t]]}
part = [d for d in data if d["answerability_status"] == "Partial"]
R["partial_diff"] = {"corr": diff(part, "correctness_score"), "faith": diff(part, "faithfulness")}

# G-V differences, full and covered, incl. refusal in pp
for name, ds in (("full", data), ("covered", cov)):
    R[f"diff_{name}"] = {k: diff(ds, k) for k in ("correctness_score", "faithfulness", "relevance", "bertscore_f1")}
    R[f"diff_{name}"]["refusal_pp"] = [x * 100 if i < 3 else x for i, x in enumerate(diff(ds, "is_refusal"))]

# question types
qt = {}
for t in ("Entity", "Event", "Temporal", "MultiHop"):
    for sub, ds in (("All", data), ("Covered", cov)):
        dd = [d for i, d in enumerate(data) if types[i] == t and (sub == "All" or d["answerability_status"] in ("Full", "Partial"))]
        qt[f"{t}|{sub}"] = {"n": len(dd), "G_corr": mean(dd, "graph_rag", "correctness_score"), "V_corr": mean(dd, "vector_only", "correctness_score"),
                            "G_ref": mean(dd, "graph_rag", "is_refusal"), "V_ref": mean(dd, "vector_only", "is_refusal"),
                            "d_corr": diff(dd, "correctness_score") if dd else None}
R["qtypes"] = qt

# strata on covered
R["strata"] = {}
for lab, f in (("arqade", lambda d: d["source"] == "arqade"), ("mobafire", lambda d: d["source"] == "mobafire"),
               ("legacy", lambda d: d.get("temporal_status") == "Legacy"), ("current", lambda d: d.get("temporal_status") == "Current")):
    dd = [d for d in cov if f(d)]
    R["strata"][lab] = {"n": len(dd), "G": mean(dd, "graph_rag", "correctness_score"), "V": mean(dd, "vector_only", "correctness_score"),
                        "d": diff(dd, "correctness_score")}

# refusal symmetry
R["refusal_sym"] = {"G_answers_V_refuses": sum(1 for d in data if not A(d, "graph_rag", "is_refusal") and A(d, "vector_only", "is_refusal")),
                    "V_answers_G_refuses": sum(1 for d in data if A(d, "graph_rag", "is_refusal") and not A(d, "vector_only", "is_refusal"))}

# chunk index of the knowledge base -> evidence quantity, distinct videos, ASR/Vision retrieval
norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
idx = []
for p in sorted(glob.glob(KB + "sanitized_build_cache_*")):
    v = os.path.basename(p)[len("sanitized_build_cache_"):]
    for cid, c in json.load(open(p + "/kv_store_text_chunks.json", encoding="utf-8")).items():
        idx.append((v, cid, norm(c.get("content", ""))))
by_head = collections.defaultdict(list)
for v, cid, t in idx:
    by_head[t[:120]].append((v, cid))


def ctx_video(c):
    t = norm(c.replace("[truncated]", ""))
    hit = by_head.get(t[:120])
    if hit:
        return hit[0][0]
    body = re.sub(r"^(Transcript|Caption):\s*", "", t)[:150]
    for v, cid, tt in idx:
        if body and body in tt:
            return v
    return None


ev = {}
for s in ("graph_rag", "vector_only"):
    n = [len(A(d, s, "evidence_contexts") or []) for d in cov]
    vids = [len({ctx_video(c) for c in (A(d, s, "evidence_contexts") or [])} - {None}) for d in cov]
    ev[s] = {"mean_items": float(np.mean(n)), "mean_distinct_videos": float(np.mean(vids))}
R["evidence"] = ev

# ASR/Vision retrieval metrics: a context is relevant if its text lies inside a relevant chunk
def rel(det):
    m = {e["evidence_id"]: e for e in det["retrieval"]["evidence"]}
    return {m[e]["chunk_id"]: norm(m[e]["text"]) for c in det["claims"] if c["status"] == "supported"
            for e in c["supporting_evidence_ids"] if e in m}


rm = {}
for s in ("asr_only", "vision_only"):
    P = []
    for d in cov:
        Rl = rel(d["answerability_details"])
        if not Rl:
            continue
        ctx = [re.sub(r"^(Transcript|Caption):\s*", "", norm(c))[:150] for c in (A(d, s, "evidence_contexts") or [])]
        first = {cid: next((k for k, c in enumerate(ctx) if c and c in t), None) for cid, t in Rl.items()}
        hits = sorted(k for k in first.values() if k is not None)
        P.append({"MRR": 1 / (hits[0] + 1) if hits else 0.0, "R@14": sum(1 for k in hits if k < 14) / len(Rl)})
    rm[s] = {k: float(np.mean([p[k] for p in P])) for k in ("MRR", "R@14")} | {"n": len(P)}
R["asr_vision_retrieval"] = rm

# MRR difference CI (G - V) on covered, from retrieval_metrics method
import retrieval_metrics as rmod
gen = {d["question_id"]: d["ablations"] for d in data}
mr = []
for d in cov:
    Rl = rmod.rel(d["answerability_details"])
    if Rl:
        g = rmod.metrics(gen[d["question_id"]]["graph_rag"].get("evidence_contexts") or [], Rl)
        v = rmod.metrics(gen[d["question_id"]]["vector_only"].get("evidence_contexts") or [], Rl)
        mr.append((g["MRR"] - v["MRR"], g["R@14"] - v["R@14"]))
R["retrieval_diff_GminusV"] = {"MRR": boot([a for a, _ in mr]), "R@14": boot([b for _, b in mr])}

# frames with champion prediction, whole KB
fr_all = fr_known = 0
for p in sorted(glob.glob(KB + "sanitized_build_cache_*")):
    v = os.path.basename(p)[len("sanitized_build_cache_"):]
    try:
        fr = json.load(open(p + "/kv_store_video_frames.json", encoding="utf-8"))
    except FileNotFoundError:
        continue
    fr = fr.get(v) or next(iter(fr.values()), {})
    for x in fr.values():
        fr_all += 1
        fr_known += x.get("main_champ") not in (None, "UNKNOWN")
R["frames"] = {"frames": fr_all, "with_champion": fr_known, "share": fr_known / max(1, fr_all)}

# answerability review flags and supported claims on Partial
R["review_flags"] = sum(1 for d in data if (d.get("answerability_details") or {}).get("requires_review"))
R["supported_claims_partial"] = sum(1 for d in part for c in d["answerability_details"]["claims"] if c["status"] == "supported")
R["claims_per_q"] = float(np.mean([len(d["answerability_details"]["claims"]) for d in data]))
R["type_counts_covered"] = collections.Counter(types[i] for i, d in enumerate(data) if d["answerability_status"] in ("Full", "Partial"))
json.dump(R, open(P.WORK / "stratified_stats.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
