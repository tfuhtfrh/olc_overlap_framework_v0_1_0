"""complex144 full graph: compression when the reference orientation is used instead of the computed one.
    python diag/c144_full_reference_labeling.py <complex144 dataset dir>"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import networkx as nx, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from pipeline import problem_from_graphml
from mimo_strand import compress_strand, strand_structure
DATA = sys.argv[1]
P = problem_from_graphml(DATA + '/graph_full_oriented.graphml'); G = P.G
one = nx.read_graphml(DATA + '/graph.graphml')
order = json.load(open(DATA + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
side = {v: (0 if v in one else 1) for v in G}
reads = sorted({P.phys[v] for v in G}); ri = {r: i for i, r in enumerate(reads)}
bad = sorted({tuple(sorted((ri[P.phys[u]], ri[P.phys[v]]))) for u, v in G.edges() if side[u] != side[v]})
A = np.zeros((len(bad), len(reads)))
for j, (a, b) in enumerate(bad): A[j, a] = A[j, b] = 1
res = milp(np.ones(len(reads)), constraints=LinearConstraint(A, 1, np.inf), integrality=np.ones(len(reads)), bounds=Bounds(0, 1))
both = {reads[i] for i in range(len(reads)) if res.x[i] > 0.5}
print('reference labeling: frustrated read pairs', len(bad), 'min cover', len(both), sorted(pos[r] for r in both))
t0 = time.time(); K = compress_strand(P, labeling=(side, both)); print(json.dumps(K.stats), round(time.time() - t0, 1))
print('visible read positions', sorted({pos[d['phys']] for v, d in K.nodes.items() if d['kind'] == 'orig'}))
