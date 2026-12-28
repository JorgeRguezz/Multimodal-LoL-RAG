"""Knowledge-base statistics: per-video nodes and edges, unique node ids and edge pairs, chunks, segments,
global-graph size, cross-video nodes and number of videos reached by the global graph."""
import _paths as P  # repository paths and environment overrides
import glob
import json
import os
import sys

import networkx as nx


def stats(root):
    stores = sorted(glob.glob(os.path.join(root, "sanitized_build_cache_*")))
    n_nodes = n_edges = n_chunks = n_segments = n_frames = 0
    uniq_nodes, uniq_edges = set(), set()
    chunk_entity_nodes = 0
    for s in stores:
        g = nx.read_graphml(os.path.join(s, "graph_chunk_entity_relation_clean.graphml"))
        n_nodes += g.number_of_nodes()
        n_edges += g.number_of_edges()
        uniq_nodes.update(g.nodes())
        uniq_edges.update(tuple(sorted(e)) for e in g.edges())
        for name, attr in (("kv_store_text_chunks.json", "c"), ("kv_store_video_segments.json", "s"),
                           ("kv_store_video_frames.json", "f")):
            p = os.path.join(s, name)
            if os.path.exists(p):
                d = json.load(open(p, encoding="utf-8"))
                if attr == "c":
                    n_chunks += len(d)
                elif attr == "s":
                    n_segments += sum(len(v) if isinstance(v, dict) else 1 for v in d.values())
                else:
                    n_frames += len(d)
    out = {"videos": len(stores), "per_video_nodes": n_nodes, "per_video_edges": n_edges,
           "unique_nodes": len(uniq_nodes), "unique_edge_pairs": len(uniq_edges),
           "chunks": n_chunks, "segments": n_segments}
    gg = os.path.join(root, "sanitized_global", "graph_AetherNexus.graphml")
    if os.path.exists(gg):
        g = nx.read_graphml(gg)
        out["global_nodes"] = g.number_of_nodes()
        out["global_edges"] = g.number_of_edges()
        # cross-video nodes: source chunks from >= 2 videos
        chunk2vid = {}
        for s in stores:
            vid = os.path.basename(s)[len("sanitized_build_cache_"):]
            p = os.path.join(s, "kv_store_text_chunks.json")
            if os.path.exists(p):
                for cid in json.load(open(p, encoding="utf-8")):
                    chunk2vid[cid] = vid
        cross, vids_in_global = 0, set()
        for _, a in g.nodes(data=True):
            src = str(a.get("source_id", ""))
            vs = {chunk2vid[c] for c in src.split("<SEP>") if c in chunk2vid}
            vids_in_global |= vs
            cross += len(vs) >= 2
        out["global_cross_video_nodes"] = cross
        out["videos_reached_by_global_graph"] = len(vids_in_global)
    return out


if __name__ == "__main__":
    res = stats(P.KB)
    print(json.dumps(res, indent=1))
    json.dump(res, open(P.WORK / "kb_stats.json", "w"), indent=1)
