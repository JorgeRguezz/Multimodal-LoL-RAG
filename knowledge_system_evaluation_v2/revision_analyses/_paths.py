"""Shared paths for the revision analyses.

Every location can be overridden with an environment variable; nothing outside the
repository is assumed. The data themselves (evaluated dataset, knowledge-base caches,
annotation sheets, videos) are not distributed with the repository.

  EVAL_DATASET           evaluated benchmark JSON (493 questions, one entry per question,
                         with answerability labels and per-system answers/scores under "ablations")
  SANITIZED_CACHE_ROOT   sanitized knowledge-base cache (read by knowledge_inference.config)
  FIRST_BATCH_KB         optional: sanitized cache of the first processing batch, used only to
                         order videos (corpus-size analysis) and to restrict audits to later videos
  WORK_DIR               where intermediate files, annotation sheets and outputs are written
  VIDEOS_DIR, FFMPEG, LLAMA_SERVER, GGUF   tools used by the timestamp and latency measurements
"""
import glob
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "knowledge_system_evaluation_v2" / "phase_1_2_3_4_scripts"),
                str(REPO / "knowledge_system_evaluation_v2" / "phase_8"), str(HERE)]

from knowledge_inference import config  # noqa: E402

DATASET = Path(os.environ.get("EVAL_DATASET", REPO / "knowledge_system_evaluation_v2" / "evaluated_datasets"
                              / "community_qa_dataset_evaluated.json"))
KB = str(config.SANITIZED_CACHE_ROOT).rstrip("/\\") + "/"
FIRST_BATCH_KB = os.environ.get("FIRST_BATCH_KB")
WORK = Path(os.environ.get("WORK_DIR", HERE / "work"))
WORK.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR = os.environ.get("VIDEOS_DIR", "")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
LLAMA_SERVER = os.environ.get("LLAMA_SERVER", "llama-server")
GGUF = os.environ.get("GGUF", str(REPO / "models" / "gpt-oss-20b" / "gpt-oss-20b-F16.gguf"))


def video_names(root):
    return {os.path.basename(p)[len("sanitized_build_cache_"):] for p in glob.glob(os.path.join(root, "sanitized_build_cache_*"))}


FIRST_BATCH = video_names(FIRST_BATCH_KB) if FIRST_BATCH_KB else set()


def build_query(it):
    return f"{it.get('question_title', '')} {it.get('question_body', '')}".strip()
