"""Time-limited CP-SAT on the CBS1190 main component: on a compressed graph, or on the original (compressed.json = none).
Prints best value, bound, whether proven, and the check of the restored path on the original graph."""
import sys, time, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
from bidirected import NEG, BiProblem, BiCompressed
from mimo_compress import compress
from mimo_solve import restore
from bi_solve import solve_cpsat
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); TL = float(sys.argv[5])
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}, {v[:-1]: lam for v in G})
t = time.time()
D = compress(BP.oriented(), hidden=set()) if sys.argv[4] == 'none' else BiCompressed.from_json(json.load(open(sys.argv[4]))).expand()
t1 = time.time(); val, sol, st = solve_cpsat(D, TL); t2 = time.time()
out = dict(graph=sys.argv[4], solver_nodes=len(D.nodes), solver_arcs=len(D.edges), solver_pairs=len(D.pairs), time_limit=TL,
           value=None if val == NEG else val, status=st, sec_prepare=round(t1 - t, 1), sec_solve=round(t2 - t1, 1))
if sol:
    p = restore(D, sol); v0, why = BP.value(p)
    out.update(reads_on_path=len(p), check=why, original_value=v0, consistent=bool(why == 'ok' and abs(v0 - val) <= 1e-6 * max(1, abs(val))))
print(json.dumps(out))
