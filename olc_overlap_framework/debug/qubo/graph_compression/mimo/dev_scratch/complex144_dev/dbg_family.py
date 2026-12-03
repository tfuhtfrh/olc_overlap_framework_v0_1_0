import json, random, sys, inspect
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import numpy as np
import test_strand as TS
from mimo_compress import NEG, Compressed
import mimo_solve
from mimo_solve import solve_bruteforce
from mimo_strand import compress_strand
from pipeline import drop_mirror_components
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
src = inspect.getsource(mimo_solve.solve_milp)
i = src.index("    A = lil_matrix((len(rows), N))")
# tag rows by family through the line that created them
src = src[:i] + "    return rows, lo, hi, lb, ub, integ, cobj\n"
src = src.replace("        rows.append(entries); lo.append(l); hi.append(u)", "        rows.append(entries); lo.append(l); hi.append(u); fam.append(sys._getframe(1).f_lineno)")
src = src.replace("    rows = []; lo = []; hi = []", "    rows = []; lo = []; hi = []; fam.clear()")
fam = []
ns = dict(vars(mimo_solve)); ns['fam'] = fam; ns['sys'] = sys; exec(src, ns)
lines = src.split('\n')
cases = [(21, 52), (21, 163), (21, 307), (21, 493), (22, 126), (22, 453)]
agg = {}
for seed, target in cases:
    rng = random.Random(seed)
    for it in range(target + 1): kind, P = TS.make(rng)
    Q, _ = drop_mirror_components(P)
    K = Compressed.from_json(json.loads(json.dumps(compress_strand(Q).to_json())))
    ref = solve_bruteforce(K)[0]
    rows, lo, hi, lb, ub, integ, cobj = ns['solve_milp'](K)
    fams = sorted(set(fam))
    def solve(drop):
        keep = [k for k in range(len(rows)) if fam[k] != drop]
        A = lil_matrix((len(keep), len(cobj)))
        for r, k in enumerate(keep):
            for j, val in rows[k]: A[r, j] += val
        res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), [lo[k] for k in keep], [hi[k] for k in keep]), integrality=integ, bounds=Bounds(lb, ub), options=dict(mip_rel_gap=0))
        return None if res.x is None else -res.fun
    for f in [None] + fams:
        agg.setdefault(f, []).append(solve(f) == ref if f is None or True else None)
for f, oks in agg.items():
    print(oks, 'drop:', None if f is None else lines[f - 1].strip()[:110])
