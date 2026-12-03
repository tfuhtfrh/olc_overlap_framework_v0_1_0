"""CBS1190 main component: orientation labelling by the exact MILP (time limited) vs the greedy one."""
import sys, time, json
sys.path.insert(0, sys.argv[1])
from pipeline import problem_from_graphml
from mimo_strand import strand_structure, two_face_reads
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero'); G = P.G
mate, sym = strand_structure(P)
t = time.time(); side, both, info = two_face_reads(P, mate, sym, exact_limit=100000, time_limit=float(sys.argv[4]))
print('orientation (MILP)', info, '%.1fs' % (time.time() - t), flush=True)
print('edges joining the two sides', sum(1 for u, v in G.edges() if side[u] != side[v]), flush=True)
json.dump(dict(both=sorted(both), side=side), open(sys.argv[3], 'w'))
