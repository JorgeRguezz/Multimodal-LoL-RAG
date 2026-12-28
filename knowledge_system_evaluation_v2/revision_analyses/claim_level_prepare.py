"""Claim-level evaluation, step 1: for every non-refused answer to a Partial question, list the corpus-supported
reference claims and write a blinded, shuffled sheet (WORK_DIR/B_blind.json) plus its key."""
import _paths as P  # repository paths and environment overrides
import json,sys,random,re
d=json.load(open(P.DATASET,encoding='utf-8'))
print(len(d), list(d[0].keys())[:30]); print(list(d[0]['ablations']['graph_rag'].keys()))
import collections; print(collections.Counter(it['answerability_status'] for it in d))
rows=[]
for s in ['graph_rag','vector_only']:
  for i,it in enumerate(d):
    if it['answerability_status']!='Partial': continue
    a=it['ablations'][s]
    if a['is_refusal']: continue
    cl=[{'claim_id':c['claim_id'],'text':c['text']} for c in it['answerability_details']['claims'] if c['status']=='supported']
    rows.append({'system':s,'idx':i,'question':it['question_title'],'answer':a['answer'],'supported_claims':cl})
print(len(rows), sum(len(r['supported_claims']) for r in rows), collections.Counter(r['system'] for r in rows))
random.Random(13).shuffle(rows)
key={};out=[]
for n,r in enumerate(rows):
  key[f'B{n:03d}']={'system':r['system'],'idx':r['idx']}
  out.append({'item':f'B{n:03d}','question':r['question'],'answer':r['answer'],'supported_claims':r['supported_claims']})
json.dump(key,open(P.WORK/'B_blind_key.json','w'),indent=0)
json.dump(out,open(P.WORK/'B_blind.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
L=sum(len(o['answer'])+sum(len(c['text']) for c in o['supported_claims']) for o in out); print('chars',L)
