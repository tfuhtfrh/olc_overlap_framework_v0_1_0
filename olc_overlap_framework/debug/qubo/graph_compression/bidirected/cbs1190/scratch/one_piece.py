import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))
import networkx as nx
from bidirected import BiProblem, flip
from bi_pipeline import run_bi
from mimo_compress import compress
from mimo_solve import solve_milp
GA = nx.read_graphml('data/yeast_cbs1190_all.graphml')
C = max((c for c in nx.weakly_connected_components(GA) if len(c) <= 1000), key=lambda c: (len(c), ), default=None)
cs = sorted((c for c in nx.weakly_connected_components(GA) if 3 <= len(c) <= 1000), key=lambda c: (-len(c), min(c)))
C = cs[0]; S = set(C) | {flip(v) for v in C}; H = GA.subgraph(S)
BP = BiProblem.from_digraph(H, {(u, v): float(d['weight_b']) for u, v, d in H.edges(data=True)})
for solver in ('cpsat', 'milp'):
    r = run_bi(BP, solver, 120); print(solver, r['value'], r['status'], r.get('consistent'))
U = compress(BP.oriented(), hidden=set()); print('direct', solve_milp(U, 120)[0])
import collections
dec = collections.Counter()
for u, v, d in GA.edges(data=True):
    x = float(d['weight_b']) * 1e7; dec[abs(x - round(x)) < 1e-6] += 1
print('weight_b is a multiple of 1e-7:', dict(dec))
