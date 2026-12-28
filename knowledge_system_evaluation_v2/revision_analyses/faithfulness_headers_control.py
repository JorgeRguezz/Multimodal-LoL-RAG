# Provenance-header control of RAGAS Faithfulness: every non-refused answer is judged with the original evidence (A)
# and with the provenance headers seen by the generator (B). Same setup as
# knowledge_system_evaluation_v2/phase5_metrics/1_evaluate_ragas_and_fallback.py
# (llm_factory("gpt-5.4-nano"), Faithfulness(llm=...), RunConfig(timeout=600, max_workers=3), raise_exceptions=False,
#  question = title + "\n\n" + body, contexts = non-empty evidence_contexts strings).
# OPENAI_API_KEY is read from the environment or a local .env file (not versioned).
import _paths as P  # repository paths and environment overrides
import os,sys,json,argparse,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; OUT=P.WORK/'faithfulness_headers'; OUT.mkdir(exist_ok=True)
from dotenv import load_dotenv
load_dotenv()
os.environ["RAGAS_DO_NOT_TRACK"]="true"
from kb_index import build, match
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import llm_factory
from ragas.metrics import Faithfulness
from ragas.cost import get_token_usage_for_openai
DS=P.DATASET
ap=argparse.ArgumentParser(); ap.add_argument('--test',type=int,default=0); a=ap.parse_args()
d=json.load(open(DS,encoding='utf-8'))
idx=build()
def norm(v):
  if not isinstance(v,list): v=[v] if v else []
  return [c for c in v if isinstance(c,str) and c.strip()]
rows=[]; match_stats={'unique':0,'multi':0,'none':0}
for i,it in enumerate(d):
  q=f"{it.get('question_title','')}\n\n{it.get('question_body','')}".strip()
  for s in ['graph_rag','vector_only']:
    ab=it['ablations'][s]
    if ab.get('is_refusal') is not False or not ab.get('answer'): continue
    ctx=norm(ab.get('evidence_contexts',[])); src=ab.get('evidence_sources',[])
    assert len(ctx)==len(src),(i,s,len(ctx),len(src))
    hctx=[]
    for c,so in zip(ctx,src):
      m=match(c,idx); key='unique' if len(m)==1 else ('none' if not m else 'multi'); match_stats[key]+=1
      if m: e=m[0]; h=f"[video={e['video']} | time={e['time']} | chunk={e['chunk_id']} | source={so}]"
      else: h=f"[video=unknown | time=unknown | chunk=unknown | source={so}]"
      hctx.append(h+"\n"+c)
    rows.append(dict(idx=i,id=f"{it['source']}:{it['question_id']}",system=s,answerability=it['answerability_status'],stored_faith=ab.get('faithfulness'),question=q,answer=ab['answer'],ctx_A=ctx,ctx_B=hctx))
print('items',len(rows),'context matching',match_stats,flush=True)
if a.test: rows=rows[:a.test]
llm=llm_factory("gpt-5.4-nano")
out={}
for cond in ['A','B']:
  ds=Dataset.from_dict({'question':[r['question'] for r in rows],'answer':[r['answer'] for r in rows],'contexts':[r['ctx_'+cond] for r in rows]})
  t0=time.time()
  res=evaluate(ds,metrics=[Faithfulness(llm=llm)],run_config=RunConfig(timeout=600,max_workers=3),raise_exceptions=False,token_usage_parser=get_token_usage_for_openai)
  df=res.to_pandas()
  try: tu=res.total_tokens(); tok={'input_tokens':tu.input_tokens,'output_tokens':tu.output_tokens}
  except Exception as ex: tok={'error':str(ex)}
  out[cond]={'tokens':tok,'seconds':round(time.time()-t0,1)}
  for r,v in zip(rows,df['faithfulness']): r['faith_'+cond]=None if pd.isna(v) else float(v)
  print(cond,'done',out[cond],'nan',sum(r['faith_'+cond] is None for r in rows),flush=True)
tag='_test' if a.test else ''
pd.DataFrame([{k:v for k,v in r.items() if k not in('question','answer','ctx_A','ctx_B')}|{'n_contexts':len(r['ctx_A'])} for r in rows]).to_csv(OUT/f'results{tag}.csv',index=False,encoding='utf-8')
json.dump({'match_stats':match_stats,'runs':out,'n_items':len(rows)},open(OUT/f'run_meta{tag}.json','w'),indent=1)
