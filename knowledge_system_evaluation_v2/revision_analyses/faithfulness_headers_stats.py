"""Statistics of the provenance-header control: A vs stored scores, B-A per system, and Graph-RAG minus
Vector-only under each condition (bootstrap, 10,000 resamples, seed 42)."""
import _paths as P  # repository paths and environment overrides
import sys,json,numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
O=P.WORK/'faithfulness_headers'
df=pd.read_csv(O/'results.csv'); meta=json.load(open(O/'run_meta.json'))
df['covered']=df.answerability.isin(['Full','Partial'])
def boot(x):
  x=np.asarray(x,float); m=x[np.random.default_rng(42).integers(0,len(x),(10000,len(x)))].mean(1); return np.percentile(m,2.5),np.percentile(m,97.5)
def bootu(a,b):
  a=np.asarray(a,float);b=np.asarray(b,float);r=np.random.default_rng(42)
  m=a[r.integers(0,len(a),(10000,len(a)))].mean(1)-b[r.integers(0,len(b),(10000,len(b)))].mean(1); return np.percentile(m,2.5),np.percentile(m,97.5)
L=[]
ok=df.dropna(subset=['stored_faith','faith_A'])
L.append("### Control (A) vs stored values")
L.append("| System | n with both | mean stored | mean A | mean abs diff | Pearson r | exact equal |")
L.append("|---|---|---|---|---|---|---|")
for s in ['graph_rag','vector_only','all']:
  x=ok if s=='all' else ok[ok.system==s]
  L.append(f"| {s} | {len(x)} | {x.stored_faith.mean():.3f} | {x.faith_A.mean():.3f} | {(x.stored_faith-x.faith_A).abs().mean():.3f} | {np.corrcoef(x.stored_faith,x.faith_A)[0,1]:.3f} | {int((x.stored_faith-x.faith_A).abs().lt(1e-9).sum())} |")
L.append("")
L.append("### Faithfulness by condition (non-refused answers)")
L.append("| System | Subset | n (A/B scored) | stored | A: no headers | B: with headers | B−A paired [95% CI] (n pairs) |")
L.append("|---|---|---|---|---|---|---|")
for s in ['graph_rag','vector_only']:
  for sub in ['All non-refused','Covered non-refused']:
    x=df[df.system==s]; x=x[x.covered] if sub.startswith('Cov') else x
    p=x.dropna(subset=['faith_A','faith_B']); dd=p.faith_B-p.faith_A; lo,hi=boot(dd)
    L.append(f"| {s} | {sub} | {x.faith_A.notna().sum()}/{x.faith_B.notna().sum()} | {x.stored_faith.mean():.3f} | {x.faith_A.mean():.3f} | {x.faith_B.mean():.3f} | {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(p)}) |")
L.append("")
L.append("### Graph − Vector in condition B, covered subset")
c=df[df.covered]
g=c[c.system=='graph_rag'].set_index('idx'); v=c[c.system=='vector_only'].set_index('idx')
both=sorted(set(g.dropna(subset=['faith_B']).index)&set(v.dropna(subset=['faith_B']).index))
dd=g.loc[both,'faith_B']-v.loc[both,'faith_B']; lo,hi=boot(dd)
L.append(f"- Paired (questions answered by both, n={len(both)}): Graph {g.loc[both,'faith_B'].mean():.3f} vs Vector {v.loc[both,'faith_B'].mean():.3f}; Δ = {dd.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}].")
ga=g.faith_B.dropna(); va=v.faith_B.dropna(); lo,hi=bootu(ga,va)
L.append(f"- Unpaired (all covered non-refused): Graph {ga.mean():.3f} (n={len(ga)}) vs Vector {va.mean():.3f} (n={len(va)}); Δ = {ga.mean()-va.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}] (independent bootstrap).")
dA=g.loc[both,'faith_A']-v.loc[both,'faith_A']; lo,hi=boot(dA.dropna())
L.append(f"- For reference, same paired comparison in condition A: Δ = {dA.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}].")
L.append("")
L.append(f"Context matching: {meta['match_stats']}. Tokens/time: {json.dumps(meta['runs'])}")
open(O/'stats_out.md','w',encoding='utf-8').write("\n".join(L)+"\n"); print("\n".join(L))
