"""Manual coverage audit (Section IV-I): agreement among three annotators and with an LLM labeller.

Input (WORK_DIR/human_audit/):
  annotations.xlsx   one sheet per annotator (first three sheets), columns include question_id and cobertura
                     (coverage label: None / Partial / Full), one row per audited question
  llm_labels.csv     question_id, cobertura: labels of the LLM labeller on the pilot questions
Output: WORK_DIR/human_audit/results.json with the consensus distribution, Fleiss' kappa (overall, with a
bootstrap CI, and per category), pairwise Cohen's kappa, and the LLM-vs-consensus agreement and confusion matrix.
"""
import collections
import csv
import json
import random
import sys

import _paths as P
import xlsx_read

sys.stdout.reconfigure(encoding="utf-8")
H = P.WORK / "human_audit"
X = xlsx_read.read(str(H / "annotations.xlsx"))
L = ["None", "Partial", "Full"]


def sheet(n):
    r = X[n]
    h = r[0]
    return [dict(zip(h, row)) for row in r[1:] if row and row[2]]


names = list(X)[:3]
A = {f"A{k + 1}": {r["question_id"]: r for r in sheet(n)} for k, n in enumerate(names)}
ids = list(A["A1"])
assert all(set(A[n]) == set(ids) for n in A)


def cons(i):
    c = collections.Counter(A[n][i]["cobertura"] for n in A).most_common(1)[0]
    return c[0] if c[1] >= 2 else None


C = {i: cons(i) for i in ids}
R = {"n": len(ids), "consensus_dist": dict(collections.Counter(C.values())),
     "no_majority": sum(v is None for v in C.values()),
     "unanimous": sum(len({A[n][i]["cobertura"] for n in A}) == 1 for i in ids)}


def fleiss(rows, cats):
    n = len(rows[0]); N = len(rows); cnt = [[r.count(c) for c in cats] for r in rows]
    Pi = [(sum(x * x for x in c) - n) / (n * (n - 1)) for c in cnt]
    p = [sum(c[j] for c in cnt) / (N * n) for j in range(len(cats))]
    Pb = sum(Pi) / N; Pe = sum(x * x for x in p)
    return (Pb - Pe) / (1 - Pe)


def fleiss_category(rows, cat):  # category-specific kappa (Fleiss 1971)
    n = len(rows[0]); N = len(rows); x = [r.count(cat) for r in rows]
    p = sum(x) / (N * n)
    return 1 - sum(v * (n - v) for v in x) / (N * n * (n - 1) * p * (1 - p))


def kw(a, b, lin=True):
    k = 3; I = {c: i for i, c in enumerate(L)}
    W = [[1 - (abs(i - j) / 2 if lin else i != j) for j in range(k)] for i in range(k)]
    n = len(a); po = sum(W[I[x]][I[y]] for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(W[i][j] * ca[L[i]] * cb[L[j]] for i in range(k) for j in range(k)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(items, f, B=5000):
    r = random.Random(1); v = []
    for _ in range(B):
        s = [items[r.randrange(len(items))] for _ in items]; x = f(s)
        if x == x:
            v.append(x)
    v.sort()
    return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)]


rows = [[A[n][i]["cobertura"] for n in A] for i in ids]
R["fleiss"] = round(fleiss(rows, L), 3)
R["fleiss_ci95"] = boot(rows, lambda s: fleiss(s, L))
R["fleiss_per_category"] = {c: round(fleiss_category(rows, c), 3) for c in L}
pairs = [("A1", "A2"), ("A1", "A3"), ("A2", "A3")]
R["cohen_unweighted"] = {f"{a}-{b}": round(kw([A[a][i]["cobertura"] for i in ids], [A[b][i]["cobertura"] for i in ids], False), 3) for a, b in pairs}
R["cohen_linear"] = {f"{a}-{b}": round(kw([A[a][i]["cobertura"] for i in ids], [A[b][i]["cobertura"] for i in ids]), 3) for a, b in pairs}
llm_path = H / "llm_labels.csv"
if llm_path.exists():
    cl = {r["question_id"]: r["cobertura"] for r in csv.DictReader(open(llm_path, encoding="utf-8-sig"))}
    pp = [(C[i], cl[i]) for i in ids if i in cl and C[i]]
    R["llm_vs_consensus"] = dict(n=len(pp), agreement=round(sum(a == b for a, b in pp) / len(pp), 3),
                                 kappa_linear=round(kw(*zip(*pp)), 3), ci95=boot(pp, lambda s: kw(*zip(*s))),
                                 confusion_rows_consensus_cols_llm={h: {j: sum(1 for a, b in pp if a == h and b == j) for j in L} for h in L})
json.dump(R, open(H / "results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
