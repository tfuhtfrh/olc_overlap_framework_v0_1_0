"""CBS1190 main component: structure seen by the two-strand compression (orientation labels, feedback set, pieces)."""
import sys, time, json, collections
sys.path.insert(0, sys.argv[1])
import networkx as nx
from pipeline import problem_from_graphml
from mimo_compress import greedy_fvs, min_fvs
from mimo_strand import strand_structure, two_face_reads
t = time.time()
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero'); G = P.G
print('load', len(G), G.number_of_edges(), '%.1fs' % (time.time() - t), flush=True)
t = time.time(); mate, sym = strand_structure(P); print('symmetric vertices', len(sym), '%.1fs' % (time.time() - t), flush=True)
t = time.time(); side, both, info = two_face_reads(P, mate, sym); print('orientation (default)', info, '%.1fs' % (time.time() - t), flush=True)
cross = sum(1 for u, v in G.edges() if side[u] != side[v]); print('edges joining the two sides', cross, flush=True)
two_face = {v for v in sym if P.phys[v] in both}
rest = G.subgraph([v for v in G if v not in two_face and side[v] == 0]).copy()
print('side-0 graph', len(rest), rest.number_of_edges(), flush=True)
scc = sorted((len(c) for c in nx.strongly_connected_components(rest)), reverse=True)
print('side-0 SCC sizes', scc[:8], 'nontrivial', sum(1 for x in scc if x > 1), flush=True)
t = time.time(); F = greedy_fvs(rest); print('greedy FVS', len(F), '%.1fs' % (time.time() - t), flush=True)
X0 = set(rest) - set(F)
comps = sorted(nx.weakly_connected_components(rest.subgraph(X0)), key=len, reverse=True)
print('hidden candidates', len(X0), 'pieces', len(comps), 'sizes', [len(c) for c in comps[:10]], flush=True)
for C in comps[:5]:
    tails = set(); heads = set()
    for x in C:
        tails |= {u for u in G.predecessors(x) if u not in C}; heads |= {v for v in G.successors(x) if v not in C}
    print(' piece', len(C), 'entries', len(tails), 'exits', len(heads), flush=True)
deg = collections.Counter(G.out_degree(v) for v in G); print('out-degree histogram', sorted(deg.items())[:15], 'max', max(deg), flush=True)
json.dump(dict(F=sorted(F), both=sorted(both), side={v: s for v, s in side.items()}), open(sys.argv[3], 'w'))
