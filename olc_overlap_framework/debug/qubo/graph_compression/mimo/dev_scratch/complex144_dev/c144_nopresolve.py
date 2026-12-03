import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import scipy.optimize as so
from pipeline import problem_from_graphml
from mimo_compress import compress
from mimo_strand import compress_strand
import mimo_solve
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
orig = so.milp
def nop(*a, **kw):
    kw['options'] = dict(kw.get('options', {}), presolve=False); return orig(*a, **kw)
for g in ('graph_full_oriented.graphml', 'graph.graphml'):
    P = problem_from_graphml(C144 + '/' + g)
    K = compress_strand(P) if 'full' in g else compress(P); D = compress(P, hidden=set())
    for name, M in (('compressed', K), ('direct', D)):
        for tag, f in (('presolve', orig), ('no presolve', nop)):
            so.milp = f; t0 = time.time(); val, sol, st = mimo_solve.solve_milp(M, 300)
            print(g, name, tag, val, st['status'], round(time.time() - t0, 2), 's', flush=True)
