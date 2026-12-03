"""Step 13: reads made of two different molecules ("A joined to B").  Reference-free junction test.

    python -I s13_junctions.py <ava.paf> <out.json> [min_each_side=2]

In a read R, a point p is called a junction when
  - no other read's overlap runs through p (overlaps are shortened by 200 bp at each end), and
  - at least MIN other reads overlap R up to p from the left and then go on for >= 500 bp with other sequence, and
  - at least MIN others do the same from the right.
Reads >= 2 kb.  Out: {read: [positions]} plus counts for looser/stricter settings.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
import numpy as np
ava, outp = sys.argv[1], sys.argv[2]; MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 2
L = {}; ends = collections.defaultdict(list)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
    L[q] = ql; L[t] = tl
    if q == t or idn < 0.90: continue
    if qe - qs < 600: continue
    # (other read, start, end on this read, other continues before start?, other continues after end?)
    ob, oa = (ts, tl - te) if sd == '+' else (tl - te, ts)
    ends[q].append((t, qs, qe, ob >= 500, oa >= 500))
    ob, oa = (qs, ql - qe) if sd == '+' else (ql - qe, qs)
    ends[t].append((q, ts, te, ob >= 500, oa >= 500))
res = {}; loose = 0; strand = collections.Counter()
for r, hs in ends.items():
    n = L[r]
    if n < 2000: continue
    d = np.zeros(n + 1, dtype=np.int32)
    for o, s, e, cb, ca in hs: d[s + 200] += 1; d[e - 200] -= 1
    c = np.cumsum(d)[:n]
    z = np.where(c[500:n - 500] == 0)[0] + 500
    if len(z) == 0: continue
    # maximal zero runs
    brk = np.where(np.diff(z) > 1)[0]; starts = [z[0]] + [z[i + 1] for i in brk]; stops = [z[i] + 1 for i in brk] + [z[-1] + 1]
    cuts = []
    for z1, z2 in zip(starts, stops):
        if z2 - z1 > 1500: continue
        left = {o for o, s, e, cb, ca in hs if z1 - 100 <= e <= z1 + 500 and ca}
        right = {o for o, s, e, cb, ca in hs if z2 - 500 <= s <= z2 + 100 and cb}
        if len(left) >= 1 and len(right) >= 1 and len(left) + len(right) >= 3: loose += 1
        if len(left) >= MIN and len(right) >= MIN: cuts.append(int((z1 + z2) // 2))
    if cuts: res[r] = cuts
print('reads >= 2 kb with overlaps: %d ; reads with a junction (>= %d reads stopping on each side): %d (%d junctions) ; looser setting (>= 1 each side, >= 3 in all): %d junctions' % (
    sum(1 for r in ends if L[r] >= 2000), MIN, len(res), sum(len(v) for v in res.values()), loose))
json.dump(res, open(outp, 'w'))
