"""Component audit, step 2: precision/recall of entities and relations (cluster bootstrap over chunks), merge
precision, champion-identification accuracy and visual-description quality (Wilson intervals), and the
consistency of the blind re-annotation. Reads the annotated sheets under WORK_DIR/component_eval/."""
import _paths as P  # repository paths and environment overrides
import csv,json,math,random,collections,sys,re; sys.stdout.reconfigure(encoding='utf-8')
B=str(P.WORK/'component_eval')+'/'
rd=lambda p: list(csv.DictReader(open(B+p,encoding='utf-8')))
def wilson(k,n,z=1.96):
  if n==0: return (float('nan'),)*2
  p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (round(c-h,3),round(c+h,3))
def cboot(groups,f,B_=5000):  # cluster bootstrap over chunks
  r=random.Random(3); v=[]
  for _ in range(B_):
    s=[groups[r.randrange(len(groups))] for _ in groups]; x=f(s)
    if x==x: v.append(x)
  v.sort(); return (round(v[int(.025*len(v))],3),round(v[int(.975*len(v))-1],3))
def kappa(a,b):
  n=len(a); L=sorted(set(a)|set(b)); po=sum(x==y for x,y in zip(a,b))/n
  ca,cb=collections.Counter(a),collections.Counter(b); pe=sum(ca[l]*cb[l] for l in L)/n/n
  return round((po-pe)/(1-pe),3) if pe<1 else float('nan'), round(po,3)
R={}
# (2) entities/relations
it=rd('annotated/sheet1_item_labels.csv'); sm=rd('annotated/sheet1_chunk_summary.csv')
g=collections.defaultdict(lambda:[0,0,0,0,0,0])  # ent_ok, ent_n, rel_ok, rel_n, miss_e, miss_r
for x in it:
  k=0 if x['kind']=='entity' else 2; g[x['sample_no']][k]+=x['label']=='correct'; g[x['sample_no']][k+1]+=1
for s in sm: g[s['sample_no']][4]=int(s['n_missing_entities'] or 0); g[s['sample_no']][5]=int(s['n_missing_relations'] or 0)
G=list(g.values()); S=lambda s,i: sum(x[i] for x in s)
pe=lambda s: S(s,0)/S(s,1); pr=lambda s: S(s,2)/S(s,3) if S(s,3) else float('nan')
re_=lambda s: S(s,0)/(S(s,0)+S(s,4)); rr=lambda s: S(s,2)/(S(s,2)+S(s,5))
R['entities']=dict(n_chunks=len(G),n_items=S(G,1),correct=S(G,0),precision=round(pe(G),3),precision_wilson=wilson(S(G,0),S(G,1)),precision_cluster_boot=cboot(G,pe),missing=S(G,4),recall=round(re_(G),3),recall_cluster_boot=cboot(G,re_))
R['relations']=dict(n_items=S(G,3),correct=S(G,2),precision=round(pr(G),3),precision_wilson=wilson(S(G,2),S(G,3)),precision_cluster_boot=cboot(G,pr),missing=S(G,5),recall=round(rr(G),3),recall_cluster_boot=cboot(G,rr))
# (5) merges
m=rd('annotated/sheet2_merge_labels.csv'); k=sum(x['correct_merge']=='yes' for x in m)
R['merges']=dict(n=len(m),yes=k,no=sum(x['correct_merge']=='no' for x in m),unsure=sum(x['correct_merge']=='unsure' for x in m),precision=round(k/len(m),3),wilson=wilson(k,len(m)))
# (1) champion id
pred={x['id']:x for x in rd('work/champ_id_sample.csv')}; tru=rd('annotated/champ_id_labels.csv')
gp=[t for t in tru if t['true_main_champ'] not in('NOT_GAMEPLAY','ILLEGIBLE')]
ok=sum(pred[t['id']]['main_champ']==t['true_main_champ'] for t in gp)
ng=[t for t in tru if t not in gp]
R['champion_id']=dict(n=len(tru),n_gameplay=len(gp),correct_on_gameplay=ok,accuracy=round(ok/len(gp),3),wilson=wilson(ok,len(gp)),
  pred_dist_on_gameplay=dict(collections.Counter(pred[t['id']]['main_champ'] for t in gp)),
  not_gameplay=len(ng),not_gameplay_pred=dict(collections.Counter(pred[t['id']]['main_champ'] for t in ng)),
  abstain_rate_gameplay=round(sum(pred[t['id']]['main_champ']=='UNKNOWN' for t in gp)/len(gp),3),
  accuracy_when_not_unknown=(lambda a: (sum(pred[t['id']]['main_champ']==t['true_main_champ'] for t in a),len(a)))([t for t in gp if pred[t['id']]['main_champ']!='UNKNOWN']))
st=json.load(open(B+'work/frame_stats.json')); R['champion_id']['kb_wide_non_unknown_rate']=round(st['pred_known_all']/st['frames_all'],3); R['champion_id']['kb_frames']=st['frames_all']
# (3) VLM
v=rd('annotated/vlm_labels.csv'); c=collections.Counter(x['label'] for x in v)
R['vlm']=dict(n=len(v),dist=dict(c),correct_rate=round(c['correct']/len(v),3),correct_wilson=wilson(c['correct'],len(v)),correct_or_partial=round((c['correct']+c['partial'])/len(v),3),cp_wilson=wilson(c['correct']+c['partial'],len(v)),
  claims_checked=sum(int(x['n_claims_checked'] or 0) for x in v),claims_wrong=sum(int(x['n_claims_wrong'] or 0) for x in v))
R['vlm']['claim_error_rate']=round(R['vlm']['claims_wrong']/R['vlm']['claims_checked'],3); R['vlm']['claim_error_wilson']=wilson(R['vlm']['claims_wrong'],R['vlm']['claims_checked'])
# consistency (blind re-annotation)
def norm(s):
  s=s.strip()
  if '->' in s: s=s.split(':')[0]
  else: s=s.split(' [')[0].split(':')[0]
  return re.sub(r'[^A-Z0-9>]','',s.upper())
main={(x['sample_no'],x['kind'],norm(x['item'])):x['label'] for x in it}
rl=rd('work/relabel_sheet1_item_labels.csv'); pairs=[(main[(x['sample_no'],x['kind'],norm(x['item']))],x['label']) for x in rl if (x['sample_no'],x['kind'],norm(x['item'])) in main]
R['consistency']={'entities_relations':dict(n_matched=len(pairs),n_relabel=len(rl),kappa_po=kappa(*zip(*pairs)) if pairs else None)}
mm={x['sample_no']:x['correct_merge'] for x in m}; r2=rd('work/relabel_sheet2_merge_labels.csv'); p2=[(mm[x['sample_no']],x['correct_merge']) for x in r2]
R['consistency']['merges']=dict(n=len(p2),agree=sum(a==b for a,b in p2),pairs=p2)
cm={x['id']:x['true_main_champ'] for x in tru}; r3=rd('work/relabel_champ_labels.csv'); p3=[(cm[x['id']],x['true_main_champ']) for x in r3]
R['consistency']['champion']=dict(n=len(p3),agree=sum(a==b for a,b in p3))
vm={x['id']:x['label'] for x in v}; r4=rd('work/relabel_vlm_labels.csv'); p4=[(vm[x['id']],x['label']) for x in r4]
R['consistency']['vlm']=dict(n=len(p4),agree=sum(a==b for a,b in p4),kappa_po=kappa(*zip(*p4)),pairs=p4)
json.dump(R,open(B+'annotated/component_metrics.json','w',encoding='utf-8'),indent=1,ensure_ascii=False)
print(json.dumps(R,indent=1,ensure_ascii=False))
