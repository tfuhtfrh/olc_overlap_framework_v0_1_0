import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from pipeline import problem_from_graphml
from mimo_compress import NEG
from mimo_strand import compress_strand
import mimo_solve
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml')
K = compress_strand(P); print(K.stats['nodes'], K.stats['edges'], len(K.pairs), flush=True)
# same model as mimo_solve.solve_milp but with solver log
import scipy.optimize as so
orig = so.milp
def logged(*a, **kw):
    kw['options'] = dict(kw.get('options', {}), disp=True); return orig(*a, **kw)
so.milp = logged
t0 = time.time(); val, sol, st = mimo_solve.solve_milp(K, float(sys.argv[1])); print(val, st, round(time.time() - t0, 1))
