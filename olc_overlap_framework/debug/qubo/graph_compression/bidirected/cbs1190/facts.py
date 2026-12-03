# data facts quoted in the README
import sys, collections, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem, BiCompressed
G = nx.read_graphml('data/yeast_cbs1190_main.graphml')
BP = BiProblem.from_digraph(G, {(u, v): float(d['weight_b']) for u, v, d in G.edges(data=True)})
pairs = collections.defaultdict(set)
for (u, v) in BP.arcs: pairs[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
both = [k for k, s in pairs.items() if len(s) == 2]
rb = set().union(*both); print('read pairs', len(pairs), 'both orientations', len(both), 'reads involved', len(rb))
scc = sorted((len(c) for c in nx.strongly_connected_components(G)), reverse=True); print('SCC sizes', scc[:5], 'count', len(scc))
big = max(nx.strongly_connected_components(G), key=len); print('reads with both faces in the big SCC', sum(1 for v in big if v[:-1] + ('-' if v[-1] == '+' else '+') in big) // 2, 'reads in it', len({v[:-1] for v in big}))
deg = collections.Counter()
for a, b, q, k in B._read_edges(BP): deg[a] += 1; deg[b] += 1
for name in ('out/main_B_min.json', 'out/main_A_all.json'):
    K = BiCompressed.from_json(json.load(open(name))); hid = set(K.sigma)
    dv = [deg[r] for r in BP.reads if r not in hid]; dh = [deg[r] for r in hid]
    ee = sum(1 for a, b, q, k in B._read_edges(BP) if a not in hid and b not in hid)
    print(name, 'mean degree hidden %.1f visible %.1f' % (sum(dh) / len(dh), sum(dv) / len(dv)), 'edges between visible reads', ee,
          'single-read blocks', sum(1 for c in collections.Counter(K.block.values()).values() if c == 1),
          'model size', len(K.nodes) + len(K.edges) + len(K.pairs))
sg = B.choose_greedy(BP); print('hidden candidates', len(sg), 'visible before certificate', len(BP.reads) - len(sg), 'of which in a both-orientation pair', len(rb - set(sg)))
