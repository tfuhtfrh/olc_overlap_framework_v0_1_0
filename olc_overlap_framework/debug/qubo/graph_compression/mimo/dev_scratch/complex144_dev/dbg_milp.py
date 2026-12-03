import json, random, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import test_strand as TS, test_random as T1
from mimo_compress import NEG, Compressed
from mimo_solve import solve_bruteforce, solve_milp, restore
from mimo_strand import compress_strand
from pipeline import drop_mirror_components
seed, target = int(sys.argv[1]), int(sys.argv[2])
rng = random.Random(seed)
for it in range(target + 1): kind, P = TS.make(rng)
Q, _ = drop_mirror_components(P)
K = compress_strand(Q); K = Compressed.from_json(json.loads(json.dumps(K.to_json())))
val, sol = solve_bruteforce(K)
print('brute', val, sol, K.stats['nodes'], K.stats['edges'])
print('milp cuts', solve_milp(K)[0], 'no cuts', solve_milp(K, cuts=False)[0])
by = {e['id']: e for e in K.edges}
for i in sol['edges']: print(' edge', by[i], K.restore.get(i))
used = set(sol['edges'])
print('exclusive violated', [x for x in K.exclusive if x[0] in used and x[1] in used])
print('pairs among used', [(k, v, K.pair_restore.get(k)) for k, v in K.pairs.items() if k[0] in used and k[1] in used])
print('all pairs touching used', [(k, v) for k, v in K.pairs.items() if k[0] in used or k[1] in used])
print('hidden_phys', K.hidden_phys)
print('start/end', [(v, d['g'], d['h']) for v, d in K.nodes.items() if d['g'] != NEG or d['h'] != NEG][:6])
import inspect, numpy as np, mimo_solve
src = inspect.getsource(mimo_solve.solve_milp)
i = src.index("    A = lil_matrix((len(rows), N))")
src = src[:i] + "    return rows, lo, hi, ei, vi, dict(m=m, n=n, oy=oy, os_=os_, ot=ot, ou=ou, oz=oz, N=N, PR=PR, V=V)\n"
ns = dict(vars(mimo_solve)); exec(src, ns)
rows, lo, hi, ei, vi, o = ns['solve_milp'](K)
x = np.zeros(o['N'])
nodes = [sol['start']] + [by[i]['v'] for i in sol['edges']]
for i in sol['edges']: x[ei[i]] = 1
for k, v in enumerate(nodes): x[o['oy'] + vi[v]] = 1; x[o['ou'] + vi[v]] = k
x[o['os_'] + vi[nodes[0]]] = 1; x[o['ot'] + vi[nodes[-1]]] = 1
for j, (a, b, k) in enumerate(o['PR']):
    if a in used and b in used: x[o['oz'] + j] = 1
name = {}
for e in K.edges: name[ei[e['id']]] = 'x%d(%s>%s)' % (e['id'], e['u'], e['v'])
for j, (a, b, k) in enumerate(o['PR']): name[o['oz'] + j] = 'z(%d,%d)' % (a, b)
for r, ent in enumerate(rows):
    s = sum(cf * x[c] for c, cf in ent)
    if s < lo[r] - 1e-9 or s > hi[r] + 1e-9:
        print('VIOLATED row', r, 'value', s, 'range', lo[r], hi[r], [(name.get(c, c), cf) for c, cf in ent])
import warnings; warnings.simplefilter('always')
print('status with cuts', solve_milp(K)[2])
print('lo/hi sample', [(l, h) for l, h in zip(lo, hi) if not (l == -np.inf or h == np.inf or l == h)][:5])
import scipy.optimize as so
orig = so.milp
def show(c, **kw):
    r = orig(c, **kw); print('milp status', r.status, r.message); return r
so.milp = show
solve_milp(K)
print(len(rows), 'rows;', sum(1 for l, h in zip(lo, hi) if l > h), 'rows with lo > hi')
so.milp = orig
src2 = src.replace("return rows, lo, hi, ei, vi, dict(", "return rows, lo, hi, lb, ub, integ, cobj, dict(")
ns = dict(vars(mimo_solve)); exec(src2, ns)
rows, lo, hi, lb, ub, integ, cobj, o = ns['solve_milp'](K)
print('bound violations', [(name.get(c, c), x[c], lb[c], ub[c]) for c in range(o['N']) if x[c] < lb[c] - 1e-9 or x[c] > ub[c] + 1e-9])
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
A = lil_matrix((len(rows), o['N']))
for r, ent in enumerate(rows):
    for j, val in ent: A[r, j] += val
for tag, kw in (('default', {}), ('no presolve', {'presolve': False})):
    res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(lb, ub), options=dict(kw, mip_rel_gap=0))
    print(tag, res.status, res.message[:60], None if res.x is None else -res.fun)
res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(x, x))
print('fixed to brute solution', res.status, res.message[:60])
print('obj at x', float(cobj @ x), 'N', o['N'], 'rows', len(rows))
def solve(keep):
    A = lil_matrix((len(keep), o['N']))
    for r, k in enumerate(keep):
        for j, val in rows[k]: A[r, j] += val
    res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), [lo[k] for k in keep], [hi[k] for k in keep]), integrality=integ, bounds=Bounds(lb, ub), options=dict(mip_rel_gap=0))
    return res.status
allr = list(range(len(rows)))
print('all', solve(allr))
# greedy minimisation of the row set that still gives the wrong "infeasible"
keep = allr[:]
for k in allr:
    t = [q for q in keep if q != k]
    if solve(t) == 2: keep = t
print('minimal rows giving infeasible:', len(keep))
cn = dict(name)
for v, i in vi.items(): cn[o['oy'] + i] = 'y(%s)' % v; cn[o['os_'] + i] = 's(%s)' % v; cn[o['ot'] + i] = 't(%s)' % v; cn[o['ou'] + i] = 'u(%s)' % v
for k in keep: print('  ', lo[k], '<=', ' + '.join('%g*%s' % (cf, cn.get(c, c)) for c, cf in rows[k]), '<=', hi[k])
usedc = sorted({c for k in keep for c, _ in rows[k]})
print('bounds', [(cn.get(c, c), lb[c], ub[c], integ[c], cobj[c]) for c in usedc])
