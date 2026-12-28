# Independent check of chunk timestamps: re-transcribe a +-25 s audio window around
# the claimed absolute time of a sentence with whisper-large-v3 (local HF cache) and
# measure where the sentence actually is.
import _paths as P  # repository paths and environment overrides
import json,glob,os,re,sys,random,subprocess,difflib,csv; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, torch
from transformers import pipeline
C=P.KB
O=str(P.WORK)+'/'
FF=P.FFMPEG
norm=lambda s: s
first_batch=P.FIRST_BATCH
local={}
for p in glob.glob(C+'sanitized_build_cache_*'):
  v=os.path.basename(p)[22:]
  if v in first_batch: continue
  vp=list(json.load(open(p+'/kv_store_video_path.json',encoding='utf-8')).values())[0]
  if P.VIDEOS_DIR: vp=os.path.join(P.VIDEOS_DIR,os.path.basename(vp))
  if os.path.exists(vp): local[v]=vp
V=''
print('videos with source file',len(local))
pat=re.compile(r'\[(\d+\.\d+)s -> (\d+\.\d+)s\]\s*([^\[]+)')
cands=[]
for p in sorted(glob.glob(C+'sanitized_build_cache_*')):
  v=os.path.basename(p)[len('sanitized_build_cache_'):]
  if norm(v) not in local: continue
  sg=json.load(open(p+'/kv_store_video_segments.json',encoding='utf-8'))[v]
  for k,s in sg.items():
    st=float(s['time'].split('-')[0])
    sents=[(float(a),float(b),t.strip()) for a,b,t in pat.findall(s.get('transcript') or '') if len(t.split())>=6]
    if sents: cands.append((v,local[norm(v)],k,st,sents))
rng=random.Random(9); smp=rng.sample(cands,40)
asr=pipeline('automatic-speech-recognition',model='openai/whisper-large-v3',torch_dtype=torch.float16,device='cuda:0')
rows=[]
for v,f,k,st,sents in smp:
  a,b,txt=rng.choice(sents); claim=st+a
  w0=max(0.0,claim-25)
  pcm=subprocess.run([FF,'-loglevel','error','-ss',str(w0),'-t','50','-i',V+f,'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True).stdout
  audio=np.frombuffer(pcm,dtype=np.float32)
  out=asr({'raw':audio,'sampling_rate':16000},return_timestamps=True,generate_kwargs={'language':'en','task':'transcribe'})
  chunks=[(w0+(c['timestamp'][0] or 0),c['text']) for c in out['chunks']]
  # best match over windows of 1-3 consecutive whisper chunks
  best=(0,None,'')
  for i in range(len(chunks)):
    for j in range(i+1,min(i+4,len(chunks)+1)):
      t=' '.join(x[1] for x in chunks[i:j])
      r=difflib.SequenceMatcher(None,norm(txt),norm(t)).ratio()
      if r>best[0]: best=(r,chunks[i][0],t)
  rows.append(dict(video=v,segment=k,segment_start=st,sentence=txt,claimed_abs_s=round(claim,2),found_abs_s=None if best[1] is None else round(best[1],2),match_ratio=round(best[0],3),offset_s=None if best[1] is None else round(best[1]-claim,2),whisper_text=best[2].strip()))
  print(rows[-1]['video'][:30],k,rows[-1]['claimed_abs_s'],rows[-1]['found_abs_s'],rows[-1]['match_ratio'],flush=True)
with open(O+'timestamp_check.csv','w',newline='',encoding='utf-8') as fh:
  w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
