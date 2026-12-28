"""OpenAI gpt-5.4-nano judge, identical to the paper's phase5_metrics scripts.

  refusal / over-refusal : prompts of 1_evaluate_ragas_and_fallback.py (judge_refusal, judge_overrefusal)
  correctness (0-2)      : prompt of 2_evaluate_correctness.py
  faithfulness, relevance: RAGAS Faithfulness + AnswerRelevancy(strictness=1), llm_factory("gpt-5.4-nano"),
                           bge-small-en-v1.5 embeddings, RunConfig(timeout=600, max_workers=3)
Software: ragas 0.3.6 / openai 1.30.5 / langchain 0.2.6.

Budget guard: every chat.completions call is metered (prompt + completion tokens at $0.20 / $1.25 per 1M)
into WORK_DIR/openai_ledger.json, shared by all runs. A call is refused once the ledger reaches --cap-usd.
The API key (OPENAI_API_KEY) is read from the environment or a local .env file (not versioned).

Input: JSON list of {key, question, answer, contexts, gold}. Output: JSON dict key -> metrics (resumable).
"""
import _paths as P  # repository paths and environment overrides
import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv()
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
m = types.ModuleType("langchain_community.chat_models.vertexai")
m.ChatVertexAI = type("ChatVertexAI", (), {})
sys.modules.setdefault("langchain_community.chat_models.vertexai", m)

import openai  # noqa: E402
from openai.resources.chat import completions as _cc  # noqa: E402

PRICE_IN, PRICE_OUT = 0.20 / 1e6, 1.25 / 1e6
LEDGER = P.WORK / "openai_ledger.json"
_lock = threading.Lock()
CAP = [6.0]


def _ledger():
    try:
        return json.load(open(LEDGER, encoding="utf-8"))
    except Exception:
        return {"usd": 0.0, "in": 0, "out": 0, "calls": 0}


def _record(resp):
    u = getattr(resp, "usage", None)
    if u is None:
        return
    with _lock:
        L = _ledger()
        L["in"] += u.prompt_tokens or 0
        L["out"] += u.completion_tokens or 0
        L["calls"] += 1
        L["usd"] = L["in"] * PRICE_IN + L["out"] * PRICE_OUT
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(LEDGER) + ".tmp"
        json.dump(L, open(tmp, "w"), indent=1)
        os.replace(tmp, LEDGER)


def _check():
    if _ledger()["usd"] >= CAP[0]:
        raise RuntimeError(f"OpenAI budget cap {CAP[0]} USD reached")


_orig_sync, _orig_async = _cc.Completions.create, _cc.AsyncCompletions.create


def _sync(self, *a, **k):
    _check()
    r = _orig_sync(self, *a, **k)
    _record(r)
    return r


async def _async(self, *a, **k):
    _check()
    r = await _orig_async(self, *a, **k)
    _record(r)
    return r


_cc.Completions.create, _cc.AsyncCompletions.create = _sync, _async
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
MAX_FALLBACK_CONTEXTS = 5


def call_json(prompt, required, system="You are a strict JSON-outputting evaluator."):
    last = None
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model="gpt-5.4-nano",
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format={"type": "json_object"}, temperature=0.0)
            res = json.loads(r.choices[0].message.content)
            if all(k in res for k in required):
                return res
            last = ValueError(f"missing keys in {res}")
        except RuntimeError as e:
            if "budget cap" in str(e):
                raise
            last = e
        except Exception as e:
            last = e
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"OpenAI JSON call failed: {last}")


def judge_refusal(question, answer):
    prompt = f"""You are an expert AI evaluator.
Your task is to determine whether an AI system refused to answer a user's question.

[Inputs]
Question: {question}
Generated Answer: {answer}

[Instructions]
1. Set "is_refusal" to true only if the Generated Answer explicitly states that it cannot answer, cannot determine, lacks enough information, lacks context/evidence, or that the provided clips/context do not contain the answer.
2. Do not mark cautious answers as refusals if they still provide a substantive answer.
3. Provide a brief 1-sentence reason.

Respond ONLY with a JSON object in this exact format:
{{
    "is_refusal": true/false,
    "reason": "..."
}}
"""
    r = call_json(prompt, ["is_refusal", "reason"])
    return bool(r.get("is_refusal", False)), r.get("reason", "")


def judge_overrefusal(question, answer, contexts):
    context_text = "\n\n".join(contexts[:MAX_FALLBACK_CONTEXTS])
    prompt = f"""You are an expert AI evaluator.
The AI system's answer refused to answer the user's question. Your task is to determine whether this refusal was an over-refusal.

[Inputs]
Question: {question}
Generated Answer: {answer}
Retrieved Context:
{context_text}

[Instructions]
1. Read the Retrieved Context.
2. If the context contains sufficient factual information to answer the Question, set "is_overrefusal" to true.
3. If the context does not contain sufficient factual information to answer the Question, set "is_overrefusal" to false.
4. Provide a brief 1-sentence reason.

Respond ONLY with a JSON object in this exact format:
{{
    "is_overrefusal": true/false,
    "reason": "..."
}}
"""
    r = call_json(prompt, ["is_overrefusal", "reason"])
    return bool(r.get("is_overrefusal", False)), r.get("reason", "")


def judge_correctness(question, gold, answer):
    prompt = f"""You are an impartial expert judge evaluating an AI-generated answer for a League of Legends knowledge base.

[Inputs]
Question: {question}
Gold Answer (Community Accepted): {gold}
Generated Answer (System Output): {answer}

[Task]
Evaluate the Reference Answer Correctness of the Generated Answer compared to the Gold Answer.
Do NOT penalize the Generated Answer if it includes extra *correct* context, as long as it solves the problem equally well.

[Scoring Rubric - Strict 0 to 2 Scale]
0 (Incorrect or non-answer): The response is materially wrong, contradicts the reference answer, invents important facts, or does not answer the question.
1 (Partially correct): The response captures some of the relevant answer but has a material omission, ambiguity, or factual error compared to the Gold Answer.
2 (Substantially correct): The response directly and correctly answers the question and is consistent with the Gold Answer.

Respond ONLY with a JSON object in this exact format:
{{
    "correctness_score": <int 0, 1, or 2>,
    "correctness_reason": "<1-sentence justification>"
}}
"""
    r = call_json(prompt, ["correctness_score"], system="You are a strict JSON-outputting academic evaluator.")
    return r.get("correctness_score", 0), r.get("correctness_reason", "")


def run(items, metrics, outf, workers):
    res = json.load(open(outf, encoding="utf-8")) if outf.exists() else {}
    save_lock = threading.Lock()

    def save():
        tmp = str(outf) + ".tmp"
        json.dump(res, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, outf)

    def task(it):
        r = res.get(it["key"], {})
        try:
            if "refusal" in metrics and "is_refusal" not in r:
                ref, why = judge_refusal(it["question"], it["answer"])
                over = False
                if ref and it["contexts"]:
                    over, why2 = judge_overrefusal(it["question"], it["answer"], it["contexts"])
                    why = f"Refusal: {why} Overrefusal: {why2}"
                r.update(is_refusal=ref, is_overrefusal=over, refusal_reason=why)
            if "correctness" in metrics and "correctness_score" not in r:
                s, why = judge_correctness(it["question"], it["gold"], it["answer"])
                r.update(correctness_score=s, correctness_reason=why)
        except RuntimeError as e:
            if "budget cap" in str(e):
                raise
            r["judge_error"] = str(e)
        with save_lock:
            res[it["key"]] = r
            if len(res) % 25 == 0:
                save()

    simple = [m for m in metrics if m in ("refusal", "correctness")]
    if simple:
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            list(ex.map(task, items))
        save()

    ragas_m = [m for m in metrics if m in ("faithfulness", "relevance")]
    if ragas_m:
        from datasets import Dataset
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import llm_factory
        from ragas.metrics import AnswerRelevancy, Faithfulness
        from ragas.run_config import RunConfig
        import pandas as pd

        llm = llm_factory("gpt-5.4-nano")
        emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5", model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 128}))
        todo = [it for it in items if any(
            (m == "faithfulness" and it["contexts"] and res.get(it["key"], {}).get("faithfulness") is None) or
            (m == "relevance" and res.get(it["key"], {}).get("relevance") is None) for m in ragas_m)]
        for start in range(0, len(todo), 60):  # chunks so progress is saved and the cap is honoured
            if _ledger()["usd"] >= CAP[0]:
                print("budget cap reached; stopping RAGAS")
                break
            chunk = todo[start:start + 60]
            mets = []
            if "faithfulness" in ragas_m:
                mets.append(Faithfulness(llm=llm))
            if "relevance" in ragas_m:
                mets.append(AnswerRelevancy(llm=llm, strictness=1))
            ds = Dataset.from_dict({"question": [c["question"] for c in chunk], "answer": [c["answer"] for c in chunk],
                                    "contexts": [c["contexts"] or [""] for c in chunk]})
            out = evaluate(ds, metrics=mets, embeddings=emb, run_config=RunConfig(timeout=600, max_workers=3),
                           raise_exceptions=False).to_pandas()
            for c, (_, row) in zip(chunk, out.iterrows()):
                r = res.setdefault(c["key"], {})
                if "faithfulness" in ragas_m and c["contexts"]:
                    f = row.get("faithfulness")
                    r["faithfulness"] = float(f) if pd.notna(f) else None
                if "relevance" in ragas_m:
                    v = row.get("answer_relevancy")
                    r["relevance"] = float(v) if pd.notna(v) else None
            save()
            print(f"[{time.strftime('%H:%M:%S')}] ragas {start + len(chunk)}/{len(todo)}  ledger {_ledger()['usd']:.3f} USD", flush=True)
    save()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", default="refusal,correctness,faithfulness,relevance")
    ap.add_argument("--cap-usd", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    CAP[0] = a.cap_usd
    items = json.load(open(a.items, encoding="utf-8"))
    before = _ledger()["usd"]
    run(items, a.metrics.split(","), a.out, a.workers)
    L = _ledger()
    print(f"done; this run {L['usd'] - before:.4f} USD; ledger total {L['usd']:.4f} USD ({L['calls']} calls)")
