"""Question types, step 2: read the annotator output (WORK_DIR/A_out_batch{0..3}.csv: idx,type,rationale and
A_out_relabel50.csv), report self-agreement (Cohen kappa) and per-type metrics with paired bootstrap CIs (Table 6)."""
import _paths as P  # repository paths and environment overrides
import sys,csv,json,collections,numpy as np
d=json.load(open(P.DATASET,encoding='utf-8')); R=str(P.WORK)+'/'
lab={}
for b in range(4):
  for r in csv.DictReader(open(R+f'work/A_out_batch{b}.csv',encoding='utf-8')): lab[int(r['idx'])]=r
assert sorted(lab)==list(range(493)), (len(lab))
T=['Entity','Event','Temporal','MultiHop']
assert all(lab[i]['type'] in T for i in lab), collections.Counter(lab[i]['type'] for i in lab)
with open(R+'question_types.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f); w.writerow(['idx','id','question','answerability','type','rationale'])
  for i,it in enumerate(d): w.writerow([i,f"{it['source']}:{it['question_id']}",it['question_title'],it['answerability_status'],lab[i]['type'],lab[i]['rationale']])
# kappa
re50={int(r['idx']):r['type'] for r in csv.DictReader(open(R+'work/A_out_relabel50.csv',encoding='utf-8'))}
a=[lab[i]['type'] for i in sorted(re50)]; b=[re50[i] for i in sorted(re50)]
po=np.mean([x==y for x,y in zip(a,b)]); ca=collections.Counter(a); cb=collections.Counter(b)
pe=sum(ca[t]*cb[t] for t in T)/len(a)**2; kappa=(po-pe)/(1-pe)
conf=collections.Counter(zip(a,b))
out=[]; P=out.append
P(f"Self-agreement on {len(a)} questions: observed agreement {po:.3f}, Cohen kappa {kappa:.3f}")
P("Confusion (first label -> blind relabel): "+", ".join(f"{x}->{y}:{n}" for (x,y),n in sorted(conf.items())))
def num(v):
  return None if v is None else float(v)
def metrics(it,s):
  a=it['ablations'][s]; return dict(corr=num(a['correctness_score']),faith=num(a['faithfulness']),rel=num(a['relevance']),ref=float(bool(a['is_refusal'])))
rng=np.random.default_rng(42)
def boot(diff):
  diff=np.array(diff); n=len(diff)
  if n<2: return (float('nan'),)*2
  idx=np.random.default_rng(42).integers(0,n,(10000,n)); m=diff[idx].mean(1)
  return np.percentile(m,2.5),np.percentile(m,97.5)
P("")
P("| Type | Subset | n | G corr | V corr | G faith | V faith | G rel | V rel | G refusal | V refusal | ΔCorr (G−V) [95% CI] | ΔRefusal (G−V) [95% CI] |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows=[]
for t in T+['All']:
  for sub in ['All 493','Covered (Full+Partial)']:
    ids=[i for i in range(493) if (t=='All' or lab[i]['type']==t) and (sub=='All 493' or d[i]['answerability_status'] in('Full','Partial'))]
    G=[metrics(d[i],'graph_rag') for i in ids]; V=[metrics(d[i],'vector_only') for i in ids]
    def mean(L,k): v=[x[k] for x in L if x[k] is not None]; return (np.mean(v) if v else float('nan'))
    dc=[g['corr']-v['corr'] for g,v in zip(G,V) if g['corr'] is not None and v['corr'] is not None]
    dr=[g['ref']-v['ref'] for g,v in zip(G,V)]
    lc,hc=boot(dc); lr,hr=boot(dr)
    r=dict(type=t,subset=sub,n=len(ids),n_pairs_corr=len(dc),G_corr=mean(G,'corr'),V_corr=mean(V,'corr'),G_faith=mean(G,'faith'),V_faith=mean(V,'faith'),G_rel=mean(G,'rel'),V_rel=mean(V,'rel'),G_ref=mean(G,'ref'),V_ref=mean(V,'ref'),dcorr=np.mean(dc) if dc else float('nan'),dcorr_lo=lc,dcorr_hi=hc,dref=np.mean(dr) if dr else float('nan'),dref_lo=lr,dref_hi=hr)
    rows.append(r)
    P(f"| {t} | {sub} | {len(ids)} | {r['G_corr']:.3f} | {r['V_corr']:.3f} | {r['G_faith']:.3f} | {r['V_faith']:.3f} | {r['G_rel']:.3f} | {r['V_rel']:.3f} | {r['G_ref']:.3f} | {r['V_ref']:.3f} | {r['dcorr']:+.3f} [{lc:+.3f}, {hc:+.3f}] | {r['dref']:+.3f} [{lr:+.3f}, {hr:+.3f}] |")
P("")
P("Type x answerability counts: "+json.dumps({t:dict(collections.Counter(d[i]['answerability_status'] for i in range(493) if lab[i]['type']==t)) for t in T}))
json.dump(rows,open(R+'question_types_results.json','w'),indent=1,default=float)
open(R+'question_types_summary.md','w',encoding='utf-8').write("\n".join(out)+"\n")
print("\n".join(out))
