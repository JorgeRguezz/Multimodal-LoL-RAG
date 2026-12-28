# Generation cost on 20 covered questions (same selection as g_retrieval_timing.py), Graph-RAG and Vector-only.
# Uses llama.cpp llama-server (LLAMA_SERVER) with the GGUF given in GGUF (F16 or Q4_K_M; TAG labels the run).
# Prompt = original format of knowledge_build/_llm.py (raw harmony string, no chat template), system prompt from
# knowledge_pipeline.game_profiles, user prompt = USER_QA_TEMPLATE with render_context_for_prompt(evidence).
# Decoding = knowledge_inference/config.py (max 2500, temp 0.1, top_p 1.0, top_k 0, repeat_penalty 1.12); retry rule of generator.py.
import _paths as P  # repository paths and environment overrides
import sys,json,random,time,asyncio,subprocess,threading,urllib.request,os
from _retrieval import *
from knowledge_inference.context_builder import render_context_for_prompt
from knowledge_inference.prompts import USER_QA_TEMPLATE, get_system_grounded_qa_prompt
from knowledge_inference.generator import RETRY_INSTRUCTION
import numpy as np
O=str(P.WORK)+'/'
SRV=P.LLAMA_SERVER
GGUF=P.GGUF; TAG=os.environ.get('TAG','f16')
d=json.load(open(DS,encoding='utf-8'))
cov=[i for i,it in enumerate(d) if it['answerability_status'] in('Full','Partial')]
sel=sorted(random.Random(20).sample(cov,20))
stores,gg=warmup()
mem=[]; stop=False
def sampler():
    while not stop:
        try: mem.append(int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().split()[0]))
        except Exception: pass
        time.sleep(0.1)
base_mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().split()[0])
th=threading.Thread(target=sampler,daemon=True); th.start()
log=open(O+f'llama_server_{TAG}.log','w')
t0=time.perf_counter()
p=subprocess.Popen([SRV,'-m',GGUF,'-ngl','99','-c','16384','-b','512','--port','18431','--host','127.0.0.1','-np','1'],stdout=log,stderr=subprocess.STDOUT)
def post(path,body=None):
    req=urllib.request.Request('http://127.0.0.1:18431'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(req,timeout=1800).read())
while True:
    try:
        if post('/health').get('status')=='ok': break
    except Exception: pass
    if p.poll() is not None: raise SystemExit('server exited; see llama_server.log')
    time.sleep(1)
t_load=time.perf_counter()-t0
sysp=get_system_grounded_qa_prompt()
FM="<|start|>assistant<|channel|>final<|message|>"
def gen(system,user,max_tokens):
    prompt=f"<|start|>system<|message|>{system}<|end|><|start|>user<|message|>{user}<|end|>"
    t=time.perf_counter(); r=post('/completion',{'prompt':prompt,'n_predict':max_tokens,'temperature':0.1,'top_p':1.0,'top_k':0,'repeat_penalty':1.12,'cache_prompt':False})
    return r,time.perf_counter()-t
async def run():
    res=[]
    q0=build_query(d[cov[0]]); i0=analyze_query(q0); h=await retrieve_all(query=q0,intent=i0,stores=stores,global_graph=gg)
    gen(sysp,USER_QA_TEMPLATE.format(question=q0,context=render_context_for_prompt(rank(h,q0,i0,stores))),64)  # warm-up
    for s in ['graph_rag','vector_only']:
        for i in sel:
            q=build_query(d[i]); intent=analyze_query(q)
            t=time.perf_counter()
            h=await (retrieve_all(query=q,intent=intent,stores=stores,global_graph=gg) if s=='graph_rag' else retrieve_chunks_dense(q,stores,k=15))
            ev=rank(h,q,intent,stores); ctx=render_context_for_prompt(ev); t_ret=time.perf_counter()-t
            user=USER_QA_TEMPLATE.format(question=q,context=ctx)
            r,tg=gen(sysp,user,2500); calls=[(r,tg)]
            if FM not in r['content'] and 'final<|message|>' not in r['content']:
                r2,tg2=gen(sysp.replace("Reasoning: medium","Reasoning: low"),user+RETRY_INSTRUCTION,1200); calls.append((r2,tg2))
            row={'system':s,'idx':i,'retrieval_s':t_ret,'n_evidence':len(ev),'calls':len(calls),
                 'generation_s':sum(c[1] for c in calls),
                 'prompt_tokens':sum(c[0]['timings']['prompt_n'] for c in calls),
                 'output_tokens':sum(c[0]['timings']['predicted_n'] for c in calls),
                 'prompt_tok_per_s':calls[0][0]['timings']['prompt_per_second'],
                 'gen_tok_per_s':calls[0][0]['timings']['predicted_per_second'],
                 'final_marker':('final<|message|>' in calls[-1][0]['content'])}
            row['end_to_end_s']=row['retrieval_s']+row['generation_s']
            res.append(row); print(s,i,round(row['generation_s'],1),row['output_tokens'],flush=True)
    return res
try:
    res=asyncio.run(run())
finally:
    stop=True; p.terminate(); p.wait(timeout=60)
props=None
json.dump({'selection':sel,'server_load_s':t_load,'baseline_mem_MiB':base_mem,'peak_mem_MiB':max(mem) if mem else None,'n_mem_samples':len(mem),'rows':res},open(O+f'generation_timing_{TAG}.json','w'),indent=1)
def pc(v,q): return float(np.percentile(v,q))
L=[]
for s in ['graph_rag','vector_only']:
    R=[r for r in res if r['system']==s]
    f=lambda k:(pc([r[k] for r in R],50),pc([r[k] for r in R],95))
    L.append(f"| {s} | {len(R)} | {f('retrieval_s')[0]:.2f} / {f('retrieval_s')[1]:.2f} | {f('generation_s')[0]:.1f} / {f('generation_s')[1]:.1f} | {f('end_to_end_s')[0]:.1f} / {f('end_to_end_s')[1]:.1f} | {np.median([r['prompt_tokens'] for r in R]):.0f} | {np.median([r['output_tokens'] for r in R]):.0f} / {pc([r['output_tokens'] for r in R],95):.0f} | {np.median([r['prompt_tok_per_s'] for r in R]):.0f} | {np.median([r['gen_tok_per_s'] for r in R]):.1f} | {sum(r['calls']>1 for r in R)} | {sum(not r['final_marker'] for r in R)} |")
open(O+f'generation_table_{TAG}.md','w',encoding='utf-8').write("\n".join(L)+f"\nserver load {t_load:.1f}s; GPU memory used before server {base_mem} MiB; peak during run {max(mem) if mem else 'n/a'} MiB ({len(mem)} samples)\n")
print("\n".join(L)); print('load',t_load,'base',base_mem,'peak',max(mem) if mem else None)
