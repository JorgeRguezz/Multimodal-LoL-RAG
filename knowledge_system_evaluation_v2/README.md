# Evaluation code (IEEE Access paper)

This folder contains the code used to build the benchmark and to evaluate the system in the paper
*From Gameplay to Knowledge Graph: Multimodal Retrieval-Augmented QA for League of Legends*.

**Data are not distributed.** The benchmark questions and reference answers, the processed videos, the
knowledge-base caches, the per-question outputs and the annotation sheets are not part of this repository.
The scripts document exactly how each number in the paper was computed and can be run on data with the
same structure (see "Data format" below).

## Pipeline

| Step | Folder / script | Paper |
|---|---|---|
| Collect community questions (Arqade, MOBAFire) and filter them | `phase_1_2_3_4_scripts/arcade_forum_questions_filtered.py`, `mobafire_forum_qa_filtered.py`, `download_comments.py`, `merge_datasets.py` | IV-A |
| Keep questions about champions known to the corpus | `phase_1_2_3_4_scripts/extract_system_known_champions.py`, `filter_report_by_known_champions.py` | IV-A |
| Claim-level answerability labels (Full / Partial / None) | `phase_1_2_3_4_scripts/evaluate_answerability.py` | IV-B |
| Answers of all compared systems | `phase_1_2_3_4_scripts/run_inference_ablations.py`, `run_modality_ablations.py`, `generate_answers_chatgpt.py` | IV-C |
| Refusal, over-refusal, RAGAS faithfulness and relevance | `phase5_metrics/1_evaluate_ragas_and_fallback.py` | IV-D |
| Correctness (0-2, GPT-5.4-nano judge) | `phase5_metrics/2_evaluate_correctness.py` | IV-D |
| BERTScore | `phase5_metrics/3_evaluate_bertscore.py` | IV-D |
| Paired bootstrap CIs (Graph-RAG vs Vector-only) | `phase6_analysis/bootstrap_graph_vs_vector.py` | IV-E, IV-F |
| Corpus-size sensitivity | `phase_8/` and `revision_analyses/corpus_size_scaling.py` | IV-F |
| Additional analyses (covered subset, retrieval metrics, weights, question types, claim level, citation support, component audit, manual audit, faithfulness control, cost) | `revision_analyses/` | IV-E to IV-J |

The judges use the OpenAI API: set `OPENAI_API_KEY` in the environment or in a local `.env` file (ignored by git).
The Stack Exchange collector reads an optional `STACKEXCHANGE_KEY`.

## Data format

The evaluated dataset is a JSON list with one entry per question. The fields used by the scripts are
`question_id`, `source` (`arqade` / `mobafire`), `question_title`, `question_body`, `answer_gold`,
`temporal_status` (`Current` / `Legacy`), `answerability_status` (`Full` / `Partial` / `None`),
`answerability_details` (claims, their status and supporting evidence) and `ablations`, a dictionary with one
entry per system (`graph_rag`, `vector_only`, `bm25`, `asr_only`, `vision_only`, `vanilla_base`, `sota_base`)
holding `answer`, `evidence_contexts`, `evidence_sources`, `is_refusal`, `is_overrefusal`, `correctness_score`,
`faithfulness`, `relevance` and `bertscore_f1`.
