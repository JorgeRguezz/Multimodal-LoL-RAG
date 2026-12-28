"""Citation-support check: sample 30 covered non-refused answers per system (Random(11)),
resolve each evidence item to (video, time, chunk) in the knowledge base, and write blinded items for annotation."""
import _paths as P  # repository paths and environment overrides
import glob, json, os, random, re, sys
sys.stdout.reconfigure(encoding="utf-8")
KB = P.KB
d = json.load(open(P.DATASET, encoding="utf-8"))


def fmt(s):
    s = max(0, int(round(s))); h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


idx = []
for p in sorted(glob.glob(KB + "sanitized_build_cache_*")):
    v = os.path.basename(p)[len("sanitized_build_cache_"):]
    ch = json.load(open(p + "/kv_store_text_chunks.json", encoding="utf-8"))
    sg = json.load(open(p + "/kv_store_video_segments.json", encoding="utf-8")).get(v, {})
    for cid, c in ch.items():
        st, en = [], []
        for s in c.get("video_segment_id", []):
            seg = sg.get(str(s).rsplit("_", 1)[-1])
            if isinstance(seg, dict) and "-" in str(seg.get("time", "")):
                a, b = str(seg["time"]).split("-", 1)
                try: st.append(float(a)); en.append(float(b))
                except ValueError: pass
        idx.append(dict(video=" ".join(v.replace("_", " ").split()), chunk_id=cid,
                        time=f"{fmt(min(st))}-{fmt(max(en))}" if st else "unknown", text=c.get("content", "")))


def match(ctx):
    t = ctx.strip()
    if t.endswith("[truncated]"): t = t[:-len("[truncated]")].rstrip()
    head = t[:300]
    return [e for e in idx if e["text"].strip().startswith(head)]


samp, items = {}, []
for s in ["graph_rag", "vector_only"]:
    pool = [i for i, it in enumerate(d) if it["answerability_status"] in ("Full", "Partial") and not it["ablations"][s]["is_refusal"]]
    sm = sorted(random.Random(11).sample(pool, min(30, len(pool))))
    samp[s] = {"pool_size": len(pool), "sample_idx": sm}
    for i in sm:
        a = d[i]["ablations"][s]; ev = []
        for k, ctx in enumerate(a["evidence_contexts"]):
            m = match(ctx)
            ev.append({"no": k + 1, "video": m[0]["video"] if m else "?", "time": m[0]["time"] if m else "?",
                       "chunk": m[0]["chunk_id"] if m else "?", "n_match": len(m), "text": ctx})
        items.append({"system": s, "idx": i, "question": d[i]["question_title"], "answer": a["answer"], "evidence": ev})
random.Random(13).shuffle(items)
key, out = {}, []
for n, it in enumerate(items):
    key[f"C{n:03d}"] = {"system": it["system"], "idx": it["idx"]}
    out.append(dict(item=f"C{n:03d}", **{k: it[k] for k in ("question", "answer", "evidence")}))
O = str(P.WORK) + "/"
json.dump(samp, open(O + "C_sample.json", "w"), indent=1)
json.dump(key, open(O + "C_blind_key.json", "w"), indent=0)
json.dump(out, open(O + "C_blind.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print({s: (v["pool_size"], len(v["sample_idx"])) for s, v in samp.items()})
print("evidence items", sum(len(o["evidence"]) for o in out), "unmatched", sum(e["n_match"] == 0 for o in out for e in o["evidence"]))
print("unique chunks", len({e["chunk"] for o in out for e in o["evidence"]}))
print("answer chars", sum(len(o["answer"]) for o in out))
