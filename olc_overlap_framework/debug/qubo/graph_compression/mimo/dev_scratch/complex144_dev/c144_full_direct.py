import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
from pipeline import problem_from_graphml
from mimo_compress import compress
from mimo_solve import solve_milp, restore
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml')
t0 = time.time(); D = compress(P, hidden=set()); val, sol, st = solve_milp(D, 240)
print('direct', val, st, len(sol['edges']) + 1 if sol else None, round(time.time() - t0, 1), flush=True)
