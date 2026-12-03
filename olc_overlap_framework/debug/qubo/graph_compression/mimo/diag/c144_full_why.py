"""complex144 full graph: why can the visible reads not be hidden again?  (cycle or certificate)
    python diag/c144_full_why.py <complex144 dataset dir>      (needs results/c144_full_free/compressed.json)"""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import networkx as nx
from pipeline import problem_from_graphml
from mimo_strand import strand_structure, two_face_reads, _group, Reach
DATA = sys.argv[1]
P = problem_from_graphml(DATA + '/graph_full_oriented.graphml'); G = P.G
order = json.load(open(DATA + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
K = json.load(open(ROOT / 'results/c144_full_free/compressed.json'))
mate, sym = strand_structure(P); side, both, _ = two_face_reads(P, mate, sym); R = Reach(G)
hidden = {v for v, r in K['hidden_phys']}
X0 = {v for v in hidden if side[v] == 0}
comp = {}
for C in nx.weakly_connected_components(G.subgraph(X0)):
    C = frozenset(C)
    for x in C: comp[x] = C
why = collections.defaultdict(list)
for v in sorted((v for v in G if v not in hidden and side[v] == 0 and P.phys[v] not in both), key=lambda v: pos[P.phys[v]]):
    near = {comp[y] for y in list(G.predecessors(v)) + list(G.successors(v)) if y in comp}
    C = frozenset({v}.union(*near))
    if not nx.is_directed_acyclic_graph(G.subgraph(C)): why['cycle'].append(pos[P.phys[v]]); continue
    g = _group(P, C, mate, R)
    if g.certified(): why['could hide'].append(pos[P.phys[v]]); continue
    k0 = g.comps[0]; rt = len([t for t in k0.tails if t != '__start__']); rh = len([h for h in k0.heads if h != '__end__'])
    why['certificate (real tails, heads = %s)' % ('>=3,>=3' if rt >= 3 and rh >= 3 else '%d,%d' % (rt, rh))].append(pos[P.phys[v]])
for k, v in why.items(): print(k, len(v), v)
# width of the visible band: how many visible side-0 vertices does a visible vertex in 4..46 link to
vis0 = [v for v in G if v not in hidden and side[v] == 0]
S = G.subgraph(vis0)
deg = [S.in_degree(v) + S.out_degree(v) for v in vis0 if 4 <= pos[P.phys[v]] <= 46]
print('visible side-0 vertices at positions 4-46:', len(deg), 'mean degree inside the visible side-0 graph', round(sum(deg) / len(deg), 1))
