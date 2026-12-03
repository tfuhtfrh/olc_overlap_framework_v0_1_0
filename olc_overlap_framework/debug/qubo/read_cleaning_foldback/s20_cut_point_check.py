"""Step 20: is the centre of an artefact fold-back really the place where the molecule turns?

    python -I s20_cut_point_check.py <ava.paf of the original reads>

s12 cuts an artefact fold-back at the centre of its self-inverted structure (150 bp removed on each side).  Two checks:
(a) base level, read against itself: at which distance from the centre do the two arms start to match?
    (100 bp windows left of the centre, searched reverse-complemented around the mirror place on the right, edlib)
(b) where do other reads (without a self-inverted structure) stop aligning while they themselves go on >= 500 bp?
    That place is the real switch point; its distance to the centre is how far the cut is off.
"""
import sys, json, collections, random
sys.path.insert(0, '.')
from common import *
import edlib
W, STEP = 100, 50
T = json.load(open('out/s11_turn_support.json')); F = T['fold']; gc = json.load(open('out/s4_gc.json')); seqs = load_reads()
art = sorted(r for r, f in F.items() if f['class'] == 'artefact_cut' and f['kind'] == 'foldback' and f['len'] >= 3000)
groups = (('not AT-rich', lambda r: gc[r] >= 0.27), ('AT-rich', lambda r: gc[r] < 0.27))
def prof(s, c):
    maxd = min(c, len(s) - c); out = []
    for b in range((maxd - W) // STEP + 1):
        d = b * STEP; tol = 300 + int(0.05 * d)
        t = s[max(0, c + d - tol):min(len(s), c + d + W + tol)]
        out.append(1 - edlib.align(rc(s[c - d - W:c - d]), t, mode='HW', task='distance')['editDistance'] / W >= 0.75)
    return out
random.seed(3)
print('(a) artefact fold-backs >= 3 kb, base-level self comparison')
for label, pick in groups:
    sub = [r for r in art if pick(r)]; sub = random.sample(sub, min(250, len(sub))); first = []; absd = collections.defaultdict(list)
    for r in sub:
        on = prof(seqs[r], F[r]['c'])
        for b, x in enumerate(on): absd[min(40, b * STEP // 250)].append(x)
        f = next((b * STEP for b in range(len(on) - 3) if sum(on[b:b + 4]) >= 3), None); first.append(10**9 if f is None else f)
    first.sort(); n = len(first)
    print('    %-12s %d reads: arms start to match at distance (quartiles) %d / %d / %d bp from the centre; within 200 bp: %d; never: %d; '
          'share of matching windows in the first 1 kb: %.2f' % (label, n, first[n // 4], first[n // 2], first[3 * n // 4], sum(x <= 200 for x in first),
          sum(x == 10**9 for x in first), sum(sum(absd[k]) for k in range(4)) / max(1, sum(len(absd[k]) for k in range(4)))))
arts = set(art); br = collections.defaultdict(list)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(sys.argv[1]):
    if q == t or idn < 0.9: continue
    for A, B, bl, bs, be, s, e in ((t, q, ql, qs, qe, ts, te), (q, t, tl, ts, te, qs, qe)):
        if A not in arts or B in F or e - s < 600: continue
        if (bl - be if sd == '+' else bs) >= 500: br[A].append(e)
        if (bs if sd == '+' else bl - be) >= 500: br[A].append(s)
print('(b) where other reads stop inside the structure (the 100 bp bin where most of them stop), distance to the centre')
res = {}
for label, pick in groups:
    off = []; n = 0
    for A in art:
        if not pick(A): continue
        f = F[A]; n += 1
        pos = [p for p in br[A] if f['lo'] + 200 < p < f['hi'] - 200]
        if not pos: continue
        m, k = collections.Counter(p // 100 for p in pos).most_common(1)[0]
        if k >= 2: off.append(abs(m * 100 + 50 - f['c']))
    off.sort(); k = len(off)
    print('    %-12s %d reads, %d with >= 2 reads stopping at one place: distance quartiles %d / %d / %d bp; within 150 bp: %d (%.0f%%); beyond 500 bp: %d (%.0f%%); beyond 1 kb: %d (%.0f%%)' % (
        label, n, k, off[k // 4], off[k // 2], off[3 * k // 4], sum(x <= 150 for x in off), 100.0 * sum(x <= 150 for x in off) / k,
        sum(x > 500 for x in off), 100.0 * sum(x > 500 for x in off) / k, sum(x > 1000 for x in off), 100.0 * sum(x > 1000 for x in off) / k))
