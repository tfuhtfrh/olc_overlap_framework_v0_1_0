import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import networkx as nx
from pipeline import problem_from_graphml
from mimo_compress import greedy_fvs, min_fvs, NEG
from mimo_strand import compress_strand, strand_structure, two_face_reads, choose_hidden_strand, _group, _shape_ok
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml'); G = P.G
one = nx.read_graphml(C144 + '/graph.graphml')
order = json.load(open(C144 + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
mate, sym = strand_structure(P)
side, both, info = two_face_reads(P, mate, sym)
ps = lambda v: '%d%s' % (pos[P.phys[v]], '' if v in one else "'")
V0 = [v for v in G if side[v] == 0 and P.phys[v] not in both]
flipped = sorted(pos[P.phys[v]] for v in V0 if v not in one)
runs = []
for p in flipped:
    if runs and p == runs[-1][1] + 1: runs[-1][1] = p
    else: runs.append([p, p])
if len(flipped) > 72:
    print('(side 0 is mostly the reverse of the reference; reporting side 1 instead)')
print('side-0 reads whose face differs from the reference graph: runs', runs)
S0 = G.subgraph(V0)
print('side0 vertices', len(V0), 'edges', S0.number_of_edges(), 'reference graph edges', one.number_of_edges())
print('edges at two-face reads', sum(1 for u, v in G.edges() if P.phys[u] in both or P.phys[v] in both))
sp = lambda e: abs(pos[P.phys[e[0]]] - pos[P.phys[e[1]]])
long_ = sorted((pos[P.phys[u]], pos[P.phys[v]]) for u, v in S0.edges() if sp((u, v)) > 5)
print('side0 long-range edges (|pos diff| > 5):', len(long_), long_)
F = min_fvs(S0); print('min FVS', len(F), sorted(pos[P.phys[v]] for v in F))
cand = set(V0) - set(F)
for C in nx.weakly_connected_components(G.subgraph(cand)):
    g = _group(P, C, mate); K = g.comps[0]
    print('cand comp size', len(C), 'real tails', sorted(pos[P.phys[t]] for t in K.tails if t != '__start__'),
          'real heads', sorted(pos[P.phys[h]] for h in K.heads if h != '__end__'), 'inst', len(g.inst), 'certified', g.certified())
