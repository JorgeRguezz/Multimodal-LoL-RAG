"""Write compact annotation views: answer, evidence index, and the text of evidence items the answer appears to cite
(video-title words or time span found in the answer). Usage: citation_support_view.py first last"""
import _paths as P  # repository paths and environment overrides
import json, re, sys
sys.stdout.reconfigure(encoding="utf-8")
items = json.load(open(P.WORK / "C_blind.json", encoding="utf-8"))
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
a0, a1 = int(sys.argv[1]), int(sys.argv[2])
for it in items[a0:a1]:
    ans = it["answer"]; na = norm(ans)
    times = set(re.findall(r"(\d{1,2}:\d{2})\s*[-\u2011\u2013\u2010\u2012\u2014]\s*(\d{1,2}:\d{2})", ans))
    print(f"##### {it['item']} | Q: {it['question']}\n--- ANSWER ---\n{ans}\n--- INDEX ---")
    cited = []
    for e in it["evidence"]:
        print(f"E{e['no']} | {e['video'][:70]} | {e['time']}")
        words = [w for w in norm(e["video"]).split() if len(w) > 3][:6]
        hit_v = sum(w in na for w in words) >= min(3, len(words))
        t0, t1 = e["time"].split("-") if "-" in e["time"] else ("?", "?")
        hit_t = any(a == t0 or b == t1 for a, b in times)
        if hit_v and (hit_t or not times): cited.append(e)
    for e in cited:
        txt = re.sub(r"\n\s*\n+", "\n", e["text"])
        cap, _, tr = txt.partition("Transcript:")
        tr = re.sub(r"\[\d+\.\d+s -> \d+\.\d+s\]", " ", tr)
        print(f"--- E{e['no']} ({e['video'][:50]} {e['time']}) ---\nTRANSCRIPT: {tr.strip()[:1200]}\nCAPTION: {cap.replace('Caption:','').strip()[:1600]}")
    print()

