import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import networkx as nx, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from pipeline import problem_from_graphml
from mimo_strand import compress_strand, strand_structure
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml'); G = P.G
one = nx.read_graphml(C144 + '/graph.graphml')
order = json.load(open(C144 + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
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
