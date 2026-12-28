"""Claim-level evaluation, step 2: unblind the judgments (WORK_DIR/B_out_blind.csv: item, claim_id, judgment in
yes/partially/no) and report claim recall per system, on questions answered by both, and over all Partial
questions with refusals counted as 0 (paired bootstrap, 10,000 resamples, seed 42)."""
import _paths as P  # repository paths and environment overrides
import csv,json,collections,numpy as np
d=json.load(open(P.DATASET,encoding='utf-8'))
key=json.load(open(P.WORK/'B_blind_key.json')); blind={r['item']:r for r in json.load(open(P.WORK/'B_blind.json',encoding='utf-8'))}
J=list(csv.DictReader(open(P.WORK/'B_out_blind.csv',encoding='utf-8-sig')))
val={'yes':1,'partially':0.5,'no':0}; per=collections.defaultdict(list); rows=[]
for r in J:
  k=key[r['item']]; jj=r['judgment'].strip(); per[(k['system'],k['idx'])].append(val[jj]); rows.append((k['system'],jj))
for it,b in blind.items(): assert len(per[(key[it]['system'],key[it]['idx'])])==len(b['supported_claims']),it
P=[i for i,it in enumerate(d) if it['answerability_status']=='Partial']
rec={s:{} for s in ['graph_rag','vector_only']}
for (s,i),v in per.items(): rec[s][i]=np.mean(v)
def boot(x):
  x=np.array(x); m=x[np.random.default_rng(42).integers(0,len(x),(10000,len(x)))].mean(1); return np.percentile(m,2.5),np.percentile(m,97.5)
out={}
for s in rec:
  a=list(rec[s].values()); allv=[rec[s].get(i,0.0) for i in P]; c=collections.Counter(j for ss,j in rows if ss==s)
  out[s]=dict(answered=len(a),claims=sum(c.values()),yes=c['yes'],part=c['partially'],no=c['no'],rec_ans=np.mean(a),ci_ans=boot(a),rec_all=np.mean(allv),ci_all=boot(allv))
both=sorted(set(rec['graph_rag'])&set(rec['vector_only'])); dd=[rec['graph_rag'][i]-rec['vector_only'][i] for i in both]
out['both']=dict(n=len(both),g=np.mean([rec['graph_rag'][i] for i in both]),v=np.mean([rec['vector_only'][i] for i in both]),d=np.mean(dd),ci=boot(dd),gt=sum(x>0 for x in dd),tie=sum(x==0 for x in dd),lt=sum(x<0 for x in dd))
dall=[rec['graph_rag'].get(i,0)-rec['vector_only'].get(i,0) for i in P]; out['all']=dict(n=len(P),d=np.mean(dall),ci=boot(dall))
out['supported_claims_partial']=sum(1 for i in P for c in d[i]['answerability_details']['claims'] if c['status']=='supported')
print(json.dumps(out,default=lambda o: float(o) if hasattr(o,'__float__') else list(o),indent=1))
json.dump(out,open(P.WORK/'B_summary.json','w'),default=lambda o: float(o) if hasattr(o,'__float__') else [float(x) for x in o],indent=1)
