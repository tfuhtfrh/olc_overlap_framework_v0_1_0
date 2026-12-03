import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), minq=int(sys.argv[5]), nproc=2)
c = collections.Counter(); seen = set(); offs = []
for (u, v), k in d.arcs.items():
    if k in seen: continue
    seen.add(k); a, b = d.travel(u), d.travel(v)
    if a is None or b is None: c['unplaced'] += 1; continue
    if d.arc_true[(u, v)]: c['consistent'] += 1; continue
    if a[2] != b[2]: c['different chromosome'] += 1; continue
    if a[0] != b[0]: c['same chromosome, opposite direction'] += 1; continue
    adv = d.L[u[:-1]] - d.records[k]['o']; off = abs((b[1] - a[1]) - adv); offs.append(off)
    c['same direction, offset %s' % ('<3 kb' if off < 3000 else '3-20 kb' if off < 20000 else '>20 kb')] += 1
for kk, vv in c.most_common(): print('  %-45s %d' % (kk, vv))
