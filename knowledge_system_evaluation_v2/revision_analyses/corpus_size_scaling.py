"""Corpus-size sensitivity (Table 7) with the phase_8 scripts, on the knowledge base in SANITIZED_CACHE_ROOT.
If FIRST_BATCH_KB is set, the video order is nested: the videos of the first processing batch first,
then the remaining videos in a seeded random order (Random(seed) over the sorted names); otherwise the
phase_8 order is used.
Run: corpus_size_scaling.py [sizes...]   -> WORK_DIR/corpus_size_scaling_results.json
"""
import _paths as P  # repository paths and environment overrides
import sys, random, glob, os, asyncio
import run_graph_rag_corpus_scaling as p8
def order(names, seed):
    first = [n for n in sorted(names) if n in P.FIRST_BATCH]
    rest = sorted(n for n in names if n not in P.FIRST_BATCH)
    random.Random(seed).shuffle(rest)
    return first + rest
if P.FIRST_BATCH:
    p8.build_video_order = order
sizes = [int(x) for x in sys.argv[1:]] or [5, 10, 20, 30, 50, 60, 70, 85]
sys.argv = ['p8', '--sizes', *map(str, sizes), '--output', str(P.WORK / os.environ.get('SC_OUT', 'corpus_size_scaling_results.json')), '--resume'] + (['--limit', os.environ['LIM']] if os.environ.get('LIM') else [])
p8.main()
