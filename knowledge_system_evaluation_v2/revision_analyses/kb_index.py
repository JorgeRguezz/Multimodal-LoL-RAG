"""Index of all chunks of the knowledge base with their video and time span (used to resolve evidence items)."""
import _paths as P  # repository paths and environment overrides
import json,glob,os,sys
sys.stdout.reconfigure(encoding='utf-8')
C=P.KB
def fmt(s):
  s=max(0,int(round(s))); h,m,sec=s//3600,(s%3600)//60,s%60
  return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"
def build():
  idx=[]
  for p in sorted(glob.glob(C+'sanitized_build_cache_*')):
    v=os.path.basename(p)[len('sanitized_build_cache_'):]
    ch=json.load(open(p+'/kv_store_text_chunks.json',encoding='utf-8'))
    sg=json.load(open(p+'/kv_store_video_segments.json',encoding='utf-8')).get(v,{})
    for cid,c in ch.items():
      st=[];en=[]
      for s in c.get('video_segment_id',[]):
        seg=sg.get(str(s).rsplit('_',1)[-1])
        if isinstance(seg,dict) and '-' in str(seg.get('time','')):
          a,b=str(seg['time']).split('-',1)
          try: st.append(float(a)); en.append(float(b))
          except: pass
      span=f"{fmt(min(st))}-{fmt(max(en))}" if st else 'unknown'
      idx.append(dict(video=v,chunk_id=cid,time=span,start=min(st) if st else None,end=max(en) if en else None,text=c.get('content','')))
  return idx
def match(ctx,idx):
  t=ctx.strip(); 
  if t.endswith('[truncated]'): t=t[:-len('[truncated]')].rstrip()
  head=t[:300]
  m=[e for e in idx if e['text'].strip().startswith(head)]
  return m
if __name__=='__main__':
  idx=build(); print(len(idx), 'chunks', len(set(e['video'] for e in idx)),'videos'); print(idx[0]['text'][:300]); print(idx[0]['time'])
