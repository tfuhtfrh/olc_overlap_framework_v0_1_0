"""Does the updated shared solve_milp prove the optimum on the bidirected thread's compressed complex144 graph?"""
import sys, time, json
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
sys.path.insert(0, __import__('os').environ.get('BIDIRECTED', str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'bidirected')))   # the bidirected implementation, on another branch of this repository
import bi_pipeline as B
from mimo_solve import solve_milp, restore
BP = B.biproblem_from_graphml(C144 + '/graph_full_oriented.graphml')
K = B.compress_bi(BP); D = K.expand()
print('expanded', len(D.nodes), 'nodes', len(D.edges), 'arcs', len(D.pairs), 'pairs; restore sample', next(iter(D.restore.values()))[:4], flush=True)
for tag in ('as is (hidden vertices counted per orientation)', 'with hidden_phys (per read)'):
    if tag.startswith('with'):
        D.hidden_phys = {v: v[:-1] for p in list(D.restore.values()) + [q for pr in D.pair_restore.values() for q in pr] for v in p if v not in D.nodes}
    t0 = time.time(); val, sol, st = solve_milp(D, 120)
    ok = None
    if sol is not None: v0, why = BP.value(restore(D, sol)); ok = (why, v0)
    print(tag, '->', val, st, ok, round(time.time() - t0, 1), 's', flush=True)
