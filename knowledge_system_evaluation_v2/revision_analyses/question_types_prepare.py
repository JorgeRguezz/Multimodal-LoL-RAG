"""Question types, step 1: write the 493 questions in four batches (WORK_DIR/A_batch{0..3}.json) for the LLM annotator
(guidelines in README.md) and a random subset of 50 for the blind re-annotation (A_relabel50.json).
Also writes the per-system inputs of the claim-level check (B_graph_rag.json, B_vector_only.json)."""
import _paths as P  # repository paths and environment overrides
import sys,json,random,re
d=json.load(open(P.DATASET,encoding='utf-8'))
W=str(P.WORK)+'/'
def clip(s,n): s=re.sub(r'\s+',' ',s or ''); return s[:n]+('…' if len(s)>n else '')
qs=[{'idx':i,'id':f"{it['source']}:{it['question_id']}",'title':it['question_title'],'body':clip(it['question_body'],600)} for i,it in enumerate(d)]
for b in range(4):
  json.dump(qs[b*124:(b+1)*124],open(W+f'A_batch{b}.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
sub=random.Random(7).sample(range(493),50)
json.dump([qs[i] for i in sorted(sub)],open(W+'A_relabel50.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
# Task B
for sysn in ['graph_rag','vector_only']:
  rows=[]
  for i,it in enumerate(d):
    if it['answerability_status']!='Partial': continue
    a=it['ablations'][sysn]
    if a['is_refusal']: continue
    cl=[{'claim_id':c['claim_id'],'text':c['text']} for c in it['answerability_details']['claims'] if c['status']=='supported']
    rows.append({'idx':i,'id':f"{it['source']}:{it['question_id']}",'question':it['question_title'],'answer':a['answer'],'supported_claims':cl})
  json.dump(rows,open(W+f'B_{sysn}.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
  print(sysn,len(rows),sum(len(r['supported_claims']) for r in rows))
P=[it for it in d if it['answerability_status']=='Partial']
print('partial',len(P),'with0supported',sum(1 for it in P if not any(c['status']=='supported' for c in it['answerability_details']['claims'])))
