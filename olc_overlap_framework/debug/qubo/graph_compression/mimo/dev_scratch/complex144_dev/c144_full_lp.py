import json, sys, time, collections
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import numpy as np
import scipy.optimize as so
from pipeline import problem_from_graphml
from mimo_compress import NEG, compress
from mimo_strand import compress_strand
import mimo_solve
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml')
order = json.load(open(C144 + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
orig = so.milp; cap = {}
def lp(c, **kw):
    kw['integrality'] = np.zeros(len(c)); r = orig(c, **kw); cap['x'] = r.x; cap['fun'] = r.fun
    raise KeyboardInterrupt
KS = (('direct', compress(P, hidden=set())), ('compressed', compress_strand(P)))
so.milp = lp
for name, K in KS:
    try: mimo_solve.solve_milp(K, 60)
    except KeyboardInterrupt: pass
    x = cap['x']; m = len(K.edges); n = len(K.nodes)
    print(name, 'LP bound', -cap['fun'], 'nodes', n, 'edges', m)
    if name == 'direct': continue
    V = list(K.nodes)
    lab = lambda v: v if v.startswith('__') else '%d%s' % (pos[K.nodes[v]['phys']], v[-1])
    byvia = collections.defaultdict(float); tot = 0
    for k, e in enumerate(K.edges):
        tot += x[k] * e['w']
        byvia[e['via']] += x[k] * e['w']
    print('edge score total', tot, 'via None', byvia[None])
    for via, val in sorted(byvia.items(), key=lambda t: -t[1])[:8]:
        if via is None: continue
        es = [(round(x[k], 2), lab(e['u']), lab(e['v']), e['w']) for k, e in enumerate(K.edges) if e['via'] == via and x[k] > 0.01]
        best = max(e['w'] for e in K.edges if e['via'] == via)
        print(' block', via, 'LP score', round(val), 'best single edge', best, 'sum x', round(sum(t[0] for t in es), 2), es)
    s = x[m + n: m + 2 * n]; t = x[m + 2 * n: m + 3 * n]
    print('starts', [(lab(V[i]), round(s[i], 2)) for i in range(n) if s[i] > 0.01]); print('ends', [(lab(V[i]), round(t[i], 2)) for i in range(n) if t[i] > 0.01])
    PR = [(a, b, k) for (a, b), k in K.pairs.items() if k != 0]; oz = m + 4 * n
    print('pair z total penalty', sum(x[oz + j] * k for j, (a, b, k) in enumerate(PR) if k != NEG))
