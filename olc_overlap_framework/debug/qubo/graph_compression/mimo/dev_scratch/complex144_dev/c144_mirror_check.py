"""Check reverse-complement symmetry and strand coupling of complex144 graphs.
Usage: python c144_mirror_check.py <graph_full_oriented.graphml> <graph_with_rc.graphml> <graph.graphml>"""
import sys, json
import networkx as nx
full = nx.read_graphml(sys.argv[1]); rc = nx.read_graphml(sys.argv[2]); one = nx.read_graphml(sys.argv[3])
flip = lambda n: n[:-1] + ('-' if n[-1] == '+' else '+')
def sym(G):
    miss = 0; wdiff = 0
    for u, v, d in G.edges(data=True):
        if not G.has_edge(flip(v), flip(u)): miss += 1
        elif str(G[flip(v)][flip(u)].get('weight')) != str(d.get('weight')): wdiff += 1
    return {'edges': G.number_of_edges(), 'edges_without_mirror': miss, 'mirror_weight_differs': wdiff}
out = {'full_symmetry': sym(full), 'rc_symmetry': sym(rc)}
ref = set(one.nodes())                      # reference-chosen orientation of each read
cross = [(u, v, d) for u, v, d in full.edges(data=True) if (u in ref) != (v in ref)]
within = [(u, v, d) for u, v, d in full.edges(data=True) if (u in ref) == (v in ref)]
w = lambda es: sum(float(d.get('weight', 0)) for *_, d in es)
out['full_within_strand_edges'] = len(within); out['full_cross_strand_edges'] = len(cross)
out['cross_weight_share'] = round(w(cross) / (w(cross) + w(within)), 4)
out['reads_touched_by_cross_edges'] = len({n[:-1] for u, v, _ in cross for n in (u, v)})
out['rc_edges_missing_in_full'] = sum(1 for u, v in rc.edges() if not full.has_edge(u, v))
for name, G in (('rc', rc), ('full', full)):
    wcc = sorted((len(c) for c in nx.weakly_connected_components(G)), reverse=True)
    scc = sorted((c for c in nx.strongly_connected_components(G) if len(c) > 1), key=len, reverse=True)
    both = [sum(1 for n in c if flip(n) in c) for c in scc]
    out[name] = {'weak_components': wcc[:4], 'scc_sizes': [len(c) for c in scc][:5], 'scc_vertices_whose_mirror_is_in_same_scc': both[:5]}
print(json.dumps(out, ensure_ascii=False, indent=1))
