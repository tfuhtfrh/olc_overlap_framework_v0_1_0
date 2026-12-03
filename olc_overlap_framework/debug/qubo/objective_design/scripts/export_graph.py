"""Export a collaborator-format graph (networkx pickle or graphml) to the compact json used by region_align.py.
usage: export_graph.py pkl|graphml SRC OUT [reads.fasta(.gz) for lengths] [main]"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
kind, src, out = sys.argv[1:4]; fasta = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != '-' else None; main_only = len(sys.argv) > 5
import networkx as nx
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
if kind == 'pkl':
    import safe_pickle
    print('pickle references:', safe_pickle.referenced_globals(src))
    G = safe_pickle.safe_load(src)
else:
    G = nx.read_graphml(src)
print(type(G).__name__, G.number_of_nodes(), G.number_of_edges())
u0 = next(iter(G.nodes)); print('node example', u0, dict(G.nodes[u0]))
e0 = next(iter(G.edges(data=True))); print('edge example', e0)
lens = {}
if fasta:
    import mappy
    for n, s, _ in mappy.fastx_read(fasta): lens[n] = len(s)
def length(v):
    d = G.nodes[v]
    return int(d['length']) if 'length' in d else lens[v[:-1]]
arcs = {}
for u, v, d in G.edges(data=True):
    span = int(d.get('aln_span') or d.get('overlap_span') or 0); idt = float(d.get('identity', 0))
    if (u, v) not in arcs or span > arcs[(u, v)][0]: arcs[(u, v)] = (span, idt)
H = nx.DiGraph(); H.add_nodes_from(G.nodes); H.add_edges_from(arcs)
if main_only:
    comp = max(nx.weakly_connected_components(H), key=len); keep = set(comp) | {flip(v) for v in comp}
    print('largest weak component %d vertices; with mirror %d' % (len(comp), len(keep)))
else: keep = set(H.nodes)
nodes = {v: length(v) for v in keep}
A = [(u, v, s, 0, 0, i, 'ORIGINAL') for (u, v), (s, i) in arcs.items() if u in keep and v in keep]
miss = sum(1 for (u, v, *_r) in A if (flip(v), flip(u)) not in arcs)
print('exported: %d oriented vertices (%d reads), %d arcs, arcs without mirror %d' % (len(nodes), len({v[:-1] for v in nodes}), len(A), miss))
import numpy as np
print('read length median %d, identity quantiles' % np.median(list(nodes.values())), np.quantile([a[5] for a in A], [0, .1, .5, .9, 1]), 'span quantiles', np.quantile([a[2] for a in A], [0, .1, .5, .9, 1]))
json.dump(dict(nodes=nodes, arcs=A), open(out, 'w'))
