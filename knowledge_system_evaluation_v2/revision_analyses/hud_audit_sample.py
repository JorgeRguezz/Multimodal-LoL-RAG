"""HUD champion-identification audit (on videos outside FIRST_BATCH_KB when it is set).
1) proxy: agreement of main_champ with the single champion named in the video title (all predicted frames);
2) sample of 40 predicted frames (Random(3)) for visual checking -> writes small JPEGs + sheet."""
import _paths as P  # repository paths and environment overrides
import json, glob, os, sys, random, re, collections, csv
from PIL import Image
sys.stdout.reconfigure(encoding='utf-8')
C = P.KB
O = str(P.WORK / 'hud') + '/'
os.makedirs(O, exist_ok=True)
first_batch = P.FIRST_BATCH
champs = set()
frames = []
for p in sorted(glob.glob(C + 'sanitized_build_cache_*')):
    v = os.path.basename(p)[22:]
    if v in first_batch: continue
    f = json.load(open(p + '/kv_store_video_frames.json', encoding='utf-8'))
    for vk, d in f.items():
        for k, fr in d.items():
            mc = (fr.get('main_champ') or 'UNKNOWN').upper()
            frames.append(dict(video=v, key=k, path=fr['frame_path'], pred=mc))
            if mc != 'UNKNOWN': champs.add(mc)
# champion names known to the matcher (from predictions + partners)
ALL = set(champs)
for p in sorted(glob.glob(C + 'sanitized_build_cache_*')):
    pass
def title_champ(v):
    t = re.sub(r"[^A-Za-z' ]", ' ', v).upper()
    hits = [c for c in ALL if re.search(r'\b' + re.escape(c) + r'\b', t)]
    return hits[0] if len(hits) == 1 else None
n = len(frames); pr = [x for x in frames if x['pred'] != 'UNKNOWN']
print('new-video frames', n, 'with prediction', len(pr), f'{100*len(pr)/n:.1f}%')
tc = {}; agree = tot = 0; per = collections.defaultdict(lambda: [0, 0])
for x in pr:
    t = tc.setdefault(x['video'], title_champ(x['video']))
    if t:
        tot += 1; ok = x['pred'] == t; agree += ok
        per[x['video']][0] += ok; per[x['video']][1] += 1
print('videos with one title champion', sum(1 for v in set(x['video'] for x in pr) if tc.get(v)), 'frames', tot, 'agree', agree, f'{100*agree/max(tot,1):.1f}%')
samp = random.Random(3).sample(range(len(pr)), 40)
rows = []
for k, i in enumerate(samp):
    x = pr[i]
    im = Image.open(x['path']).convert('RGB'); im.thumbnail((960, 960))
    fn = f'H{k:02d}.jpg'; im.save(O + fn, quality=85)
    rows.append(dict(item=f'H{k:02d}', file=fn, video=x['video'], key=x['key'], pred=x['pred'], title_champ=tc.get(x['video'])))
with open(O + 'hud_sample.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(dict(n_frames=n, n_pred=len(pr), title_frames=tot, title_agree=agree, per_video={k: v for k, v in per.items()}), open(O + 'hud_proxy.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for r in rows: print(r['item'], r['pred'], '|', r['title_champ'], '|', r['video'][:60])
