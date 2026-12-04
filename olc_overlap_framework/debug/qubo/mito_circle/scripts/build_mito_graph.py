"""Overlap graph of the cleaned reads of one high-copy element (here: the mitochondrial reads), built like the nuclear graphs.

    python build_mito_graph.py <read_cleaning_foldback dir> <reads .fa> <all-vs-all PAF of these reads> <out prefix>
                               [min_len=1000] [tol=1000] [contained=1]

Exactly the steps of the recommended nuclear preprocessing after the reads are cleaned: reads >= min_len, contained
reads recomputed (a read is contained when another read's overlap leaves at most <tol> bp uncovered at each end), graph
with the collaborator's dovetail rule through cleanlib (identity >= 0.92, overlap >= 1 kb, end tolerance 1 kb).
Every weak component is written (no minimum size); node attribute `length`.
contained=0 skips the removal of contained reads (a larger test graph: many reads on the same circle, used together
with a higher min_len to keep it small enough).

Writes <prefix>.graphml and <prefix>.build.json (numbers only).
"""
import sys, json
import networkx as nx
LIB, FA, PAF, PREFIX = sys.argv[1:5]
sys.path.insert(0, LIB)
from cleanlib import Overlaps                                   # noqa: E402
opt = dict(min_len='1000', tol='1000', contained='1'); opt.update(a.split('=', 1) for a in sys.argv[5:])
MINLEN = int(opt['min_len']); TOL = int(opt['tol'])
L = {}; name = None
for line in open(FA):
    if line[0] == '>': name = line[1:].strip().split()[0]; L[name] = 0
    else: L[name] += len(line.strip())
st = {r for r in L if L[r] >= MINLEN}
ov = Overlaps(PAF); cont = ov.contained(st, TOL) if opt['contained'] == '1' else set(); alive = st - cont
G = ov.build(alive)
for v in G: G.nodes[v]['length'] = L[v[:-1]]
nx.write_graphml(G, PREFIX + '.graphml')
comps = []; seen = set()
for C in sorted(nx.weakly_connected_components(G), key=len, reverse=True):
    reads = frozenset(v[:-1] for v in C)
    if reads in seen or len(reads) < 2: continue
    seen.add(reads); H = G.subgraph(C)
    scc = sorted((len(x) for x in nx.strongly_connected_components(H)), reverse=True)
    comps.append(dict(reads=len(reads), vertices=len(C), both_strands_inside=len(C) == 2 * len(reads), bases=sum(L[r] for r in reads),
                      arcs=H.number_of_edges(), largest_strongly_connected_parts=scc[:4]))
info = dict(options=opt, reads=len(L), bases=sum(L.values()), at_least_min_len=len(st), contained=len(cont), kept=len(alive),
            kept_bases=sum(L[r] for r in alive), kept_length_quartiles=[int(sorted(L[r] for r in alive)[int(q * (len(alive) - 1))]) for q in (0, .25, .5, .75, 1)] if alive else [],
            arcs=G.number_of_edges(), reads_without_arcs=sum(1 for r in alive if G.degree(r + '+') == 0), components_with_2_or_more_reads=comps)
json.dump(info, open(PREFIX + '.build.json', 'w'), indent=1); print(json.dumps(info, indent=1))
