"""What-if: drop the reads that cannot get one orientation, keep one strand (side 0) and compress that graph.
NOT the original problem (the dropped reads and all strand-switching paths are gone); it only shows how much of the
difficulty comes from the coupling of the two strands.
    python one_strand_whatif.py <pipeline dir> <graphml> <out prefix> [size_aware 0|1]"""
import sys, time, json
sys.path.insert(0, sys.argv[1])
import networkx as nx
from pipeline import problem_from_graphml
from mimo_compress import Problem
from mimo_strand import strand_structure, two_face_reads, compress_strand
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero'); G = P.G
mate, sym = strand_structure(P); side, both, info = two_face_reads(P, mate, sym)
keep = [v for v in G if side[v] == 0 and P.phys[v] not in both]
H = G.subgraph(keep).copy()
print('one strand without the %d two-face reads: %d vertices, %d edges, %d weak components, largest %d' % (
    len(both), len(H), H.number_of_edges(), nx.number_weakly_connected_components(H), max(map(len, nx.weakly_connected_components(H)))), flush=True)
P0 = Problem(H, {e: P.w[e] for e in H.edges()}, {v: P.c[v] for v in H}, {v: P.phys[v] for v in H})
t = time.time()
K = compress_strand(P0, fvs=('greedy',), strategies=('min',), max_cut=150, size_aware=len(sys.argv) > 4 and sys.argv[4] == '1',
                    log=lambda s: print(s, flush=True))
K.stats['seconds_compress'] = round(time.time() - t, 1)
print(json.dumps(K.stats), flush=True)
json.dump(K.stats, open(sys.argv[3] + '.stats.json', 'w'), indent=1)
