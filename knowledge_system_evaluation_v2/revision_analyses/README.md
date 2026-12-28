# Additional analyses

Scripts for the stratified, retrieval, annotation, audit and cost analyses of the paper (Sections IV-B to IV-K). They read the evaluated
dataset and the sanitized knowledge base and write everything under `WORK_DIR` (default `./work`, ignored by git).
Paths are set in `_paths.py` and can be overridden with environment variables:

| Variable | Meaning |
|---|---|
| `EVAL_DATASET` | evaluated dataset JSON (default `../evaluated_datasets/community_qa_dataset_evaluated.json`) |
| `SANITIZED_CACHE_ROOT` | sanitized knowledge base, as read by `knowledge_inference/config.py` |
| `FIRST_BATCH_KB` | optional: knowledge base of the first processing batch (nested video order, audits of later videos) |
| `WORK_DIR` | intermediate files, annotation sheets and results |
| `OPENAI_API_KEY` | judge calls (environment or local `.env`) |
| `VIDEOS_DIR`, `FFMPEG`, `LLAMA_SERVER`, `GGUF` | timestamp check and latency measurements |

Run the scripts from this folder (`python <script>.py`). Bootstrap intervals use 10,000 paired resamples with
seed 42 unless stated otherwise.

## Scripts by paper section

| Paper | Analysis | Scripts |
|---|---|---|
| IV-B, IV-F | Answerability labels and system answers on a knowledge base | `run_answerability.py`, `run_generation.py`, then `llm_judge.py` |
| IV-E, IV-F, Table 3 | MRR and Recall@14 on covered questions | `retrieval_metrics.py` |
| IV-F, Tables 5-6 | Coverage tiers, sources, temporal status, question types, evidence quantity | `stratified_stats.py`, `question_types_prepare.py`, `question_types_summary.py` |
| IV-F | Claim-level recall on Partial questions | `claim_level_prepare.py`, `claim_level_summary.py` |
| IV-F | Corpus-size sensitivity (Table 7) | `corpus_size_scaling.py` (uses `../phase_8`) |
| IV-F, Table 4 | Fused-score weight sensitivity | `weight_sensitivity.py` |
| IV-F | Citation support of answers | `citation_support_prepare.py`, `citation_support_view.py`, `citation_support_summary.py` |
| IV-F | Faithfulness with and without provenance headers | `faithfulness_headers_control.py`, `faithfulness_headers_stats.py` |
| IV-G, Table 8 | Component audit | `component_audit_sample.py`, `hud_audit_sample.py`, `timestamp_check.py`, `component_audit_metrics.py` |
| IV-I, Tables 9-10 | Manual coverage audit: inter-annotator and LLM agreement | `human_audit_agreement.py` |
| IV-J, Table 11 | Retrieval and generation latency, GPU memory | `retrieval_latency.py`, `generation_latency.py` |
| IV-G, IV-K | Degenerate and leaked-reasoning chunks | `chunk_quality.py` |
| IV-B | Knowledge-base statistics | `kb_stats.py` |

## Annotation guidelines

**Question types** (one primary type per question, from title and body only; priority Multi-hop > Temporal > Event > Entity):

- *Multi-hop / relational*: the answer relates two or more distinct game entities (matchups, counters, synergies,
  interactions between an item, rune or ability and another champion, comparisons between named entities).
- *Temporal*: explicitly about time, game phase, order or version (early/late game, skill or item order, timers,
  changes after a patch).
- *Event*: what happens or what to do in a game situation (fights, laning, objectives, rotations, tactics).
- *Entity*: properties of a single champion, item, rune, spell or ability (stats, build, how it works).

A blind re-annotation of 50 questions (`random.Random(7)`) measures self-agreement (Cohen's kappa).

**Claim-level recall**: for each corpus-supported reference claim of a Partial question, judge whether the answer
states it (`yes`, `partially`, `no`); items are shuffled and the system is hidden.

**Citation support**: for each statement of an answer that cites a video and time span, judge whether the cited
evidence supports it (`supported`, `partially`, `not_supported`, `unresolvable`).

**Component audit**: entities and relations of sampled chunks are labelled correct or incorrect against the chunk
text, with missing important entities and relations listed (precision and a recall proxy); cross-video merged nodes
are labelled as a correct merge when all source videos refer to the same real thing; HUD champion predictions are
checked on the sampled frames; visual descriptions are labelled correct, partial or incorrect.

**Manual coverage audit**: each annotator labels whether the processed videos contain the information needed to
answer the question (`None`, `Partial`, `Full`), seeing the question, the reference answer and the candidate
videos, blind to system outputs and automatic labels.
