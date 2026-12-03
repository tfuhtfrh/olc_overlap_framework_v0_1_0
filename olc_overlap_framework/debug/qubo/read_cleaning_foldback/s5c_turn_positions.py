"""Step 5c: where do the fold-back reads turn?  Use long reads that are NOT fold-back as rulers (no reference genome).

    python -I s5c_turn_positions.py <ava.paf>

For a ruler read T, every fold-back read B whose alignment to T covers one arm and stops at B's own centre is projected
onto T.  A genome palindrome or a hairpin-prone hot spot would put the turns at a few positions; random joins spread them.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
ava = sys.argv[1]
F = json.load(open('out/s5_foldback.json'))['fold']; gc = json.load(open('out/s4_gc.json'))
fb = {r for r in F if F[r]['kind'] == 'foldback'}
L = {}; rows = []
for rec in read_paf(ava):
    q, ql, qs, qe, sd, t, tl, ts, te, idn = rec; L[q] = ql; L[t] = tl
    if q != t and ((q in fb) != (t in fb)) and (q not in F or q in fb) and (t not in F or t in fb): rows.append(rec)
def rulers(at, n):
    c = sorted((r for r in L if r not in F and (gc[r] < 0.27) == at), key=lambda r: -L[r]); return c[:n]
for at, name in ((True, 'AT-rich (mitochondrial-like)'), (False, 'others (nuclear-like)')):
    R = set(rulers(at, 6 if at else 40)); turns = collections.defaultdict(list)
    for q, ql, qs, qe, sd, t, tl, ts, te, idn in rows:
        if t in R and q in fb: T, B, bs, be, s, e = t, q, qs, qe, ts, te
        elif q in R and t in fb: T, B, bs, be, s, e = q, t, ts, te, qs, qe
        else: continue
        c = F[B]['c']
        if be - bs < 500: continue
        if abs(be - c) <= 200: pos = e if sd == '+' else s           # alignment stops at B's centre on B's right side
        elif abs(bs - c) <= 200: pos = s if sd == '+' else e
        else: continue
        if 300 < pos < L[T] - 300: turns[T].append((pos, B))
    print(name)
    tot = 0; allgaps = []
    for T in sorted(R, key=lambda r: -L[r]):
        byread = {}
        for pos, B in turns[T]: byread.setdefault(B, pos)
        ps = sorted(byread.values())
        if not ps: continue
        tot += len(ps)
        # distinct turning positions: merge positions closer than 100 bp
        cl = [[ps[0]]]
        for p in ps[1:]:
            if p - cl[-1][-1] <= 100: cl[-1].append(p)
            else: cl.append([p])
        big = sorted((len(c) for c in cl), reverse=True)[:5]
        kb = collections.Counter(p // 5000 for p in ps)
        if at: print('  ruler %-16s %6d bp: %4d fold-back reads turn on it, at %4d distinct places (largest groups %s); per 5 kb: %s' % (
            T, L[T], len(ps), len(cl), big, ' '.join(str(kb.get(i, 0)) for i in range(L[T] // 5000 + 1))))
        allgaps.append((len(ps), len(cl), big[0]))
    print('  total over %d rulers: %d turning fold-back reads at %d distinct places; largest group on any ruler: %d' % (
        len(allgaps), sum(a for a, _, _ in allgaps), sum(b for _, b, _ in allgaps), max((c for _, _, c in allgaps), default=0)))
