"""Step 11: which turns could be real DNA?  A reference-free test for every read that aligns to its own reverse complement.

    python -I s11_turn_support.py <ava.paf> <out.json>

Self-inverted structure of a read A (from its - strand alignments to itself):
  fold-back : the two arms touch (gap <= 300 bp), centre c.          X rc(X)
  spaced    : the arms are separated by a spacer.                    X S rc(X)
(Choice of the self alignment: a touching one is preferred over a longer spaced one - in tandem repeats the same
fold-back also aligns with a shift of whole repeat units.)

A real inverted repeat / palindrome in the genome is seen by every read that covers it, at the same place and with the
same extent, and reads longer than the structure carry ordinary sequence on both sides of it.  A fold-back made from one
molecule runs to the end of the read and nobody else has it.  So a structure is called REAL when
  span_support >= 2 : at least two other reads (i) align to A in ONE alignment that covers the whole structure plus
                      >= 300 bp on each side of it, and (ii) have the same structure themselves: their own turn lands
                      within 100 bp of A's and their palindrome has the same half-length (+- 300 bp).  (ii) keeps out a
                      longer fold-back read that merely turns near the same place.
  same_site        : A's turn lies on the turn of such a supported read and A's palindrome is not longer than that
                      read's (A is a shorter read from the same place).
Everything else is treated as an artefact of this one molecule: cut at the turn, keep the longer side, record it.
minimap2 chains the two arms of an inverted repeat across a spacer of up to ~10 kb into one alignment, so "fold-back" here
includes inverted repeats with a short spacer; "arm" below is half of the whole structure (arms + spacer).
Also counted, for information: reads without any self-inverted structure whose alignment stops at the turn while they go on.
For the artefacts the places where such reads stop are written out ('stops', 50 bp bins): s12 uses them to find the real switch point.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
ava, outp = sys.argv[1], sys.argv[2]
gc = BaseKey(json.load(open('out/s4_gc.json')))
selfh = collections.defaultdict(list); L = {}; other = []
for rec in read_paf(ava):
    q, ql, qs, qe, sd, t, tl, ts, te, idn = rec; L[q] = ql; L[t] = tl
    if q == t:
        if sd == '-' and qe - qs >= 500: selfh[q].append((qs, qe, ts, te, idn))
    else: other.append(rec)
F = {}
for r, hs in selfh.items():
    recs = []
    for qs, qe, ts, te, idn in hs:
        lo, hi = min(qs, ts), max(qe, te); gap = max(0, max(qs, ts) - min(qe, te))
        recs.append(dict(c=round((qs + qe + ts + te) / 4.0), lo=lo, hi=hi, gap=gap, arm=round((hi - lo) / 2), idn=round(idn, 4)))
    touch = [x for x in recs if x['gap'] <= 300]
    b = max(touch or recs, key=lambda x: x['hi'] - x['lo'])
    b['kind'] = 'foldback' if touch else 'spaced'; b['len'] = L[r]; b['frac'] = round((b['hi'] - b['lo']) / L[r], 3)
    F[r] = b
old = json.load(open('out/s5_foldback.json'))['fold']
print('self-inverted reads:', len(F), collections.Counter(b['kind'] for b in F.values()),
      '| yesterday:', collections.Counter(b['kind'] for b in old.values()),
      '| spaced yesterday, fold-back now:', sum(1 for r in F if F[r]['kind'] == 'foldback' and old.get(r, {}).get('kind', 'foldback') != 'foldback'))

# evidence from the other reads
span = collections.defaultdict(set); cross = collections.defaultdict(list); straight = collections.defaultdict(set)
stops = collections.defaultdict(collections.Counter)   # A -> {50 bp bin: reads without a self-inverted structure that stop aligning there and go on >= 500 bp}
for q, ql, qs, qe, sd, t, tl, ts, te, idn in other:
    for A, B, bl, bs, be, s, e in ((t, q, ql, qs, qe, ts, te), (q, t, tl, ts, te, qs, qe)):
        f = F.get(A)
        if f is None: continue
        c = f['c']
        if s <= f['lo'] - 300 and e >= f['hi'] + 300:
            g = F.get(B)
            if g is not None:
                pos = s + (g['c'] - bs) if sd == '+' else s + (be - g['c'])
                if abs(pos - c) <= 100 and abs((g['hi'] - g['lo']) - (f['hi'] - f['lo'])) <= 600: span[A].add(B)
        if B not in F and e - s >= 600 and idn >= 0.9:
            if ((bl - be) if sd == '+' else bs) >= 500 and f['lo'] + 200 < e < f['hi'] - 200: stops[A][e // 50] += 1
            if (bs if sd == '+' else (bl - be)) >= 500 and f['lo'] + 200 < s < f['hi'] - 200: stops[A][s // 50] += 1
        if s <= c - 300 and e >= c + 300: cross[A].append((B, bs, be, sd, s, e))
        elif B not in F and e - s >= 500 and f['kind'] == 'foldback':
            if abs(e - c) <= 300 and ((bl - be) if sd == '+' else bs) >= 500: straight[A].add(B)
            if abs(s - c) <= 300 and (bs if sd == '+' else (bl - be)) >= 500: straight[A].add(B)
cls = {}
for A, f in F.items():
    f['span_support'] = len(span[A]); f['straight'] = len(straight[A])
    f['flank_left'] = f['lo']; f['flank_right'] = f['len'] - f['hi']
    if len(span[A]) >= 2: cls[A] = 'real_supported'
for A, f in F.items():
    if A in cls: continue
    for B, bs, be, sd, s, e in cross[A]:
        if cls.get(B) == 'real_supported':
            cb = F[B]['c']; pos = s + (cb - bs) if sd == '+' else s + (be - cb)
            if abs(pos - f['c']) <= 100 and f['hi'] - f['lo'] <= F[B]['hi'] - F[B]['lo'] + 400: cls[A] = 'real_same_site'; break
for A in F: F[A]['class'] = cls.get(A, 'artefact_cut')
for A in F:
    if F[A]['class'] == 'artefact_cut': F[A]['stops'] = sorted(stops[A].items())
AT = lambda r: gc[r] < 0.27
print('\nclass by kind and GC group:')
tab = collections.Counter((f['kind'], 'AT-rich' if AT(r) else 'other', f['class']) for r, f in F.items())
for k in sorted(tab): print('   %-9s %-8s %-15s %5d' % (k + (tab[k],)))
art = [f for f in F.values() if f['class'] == 'artefact_cut' and f['kind'] == 'foldback']
print('artefact fold-backs: %d ; no other read has the same structure with flanks (span_support = 0): %d ; exactly one: %d ; '
      'reads going straight on at the turn >= 1: %d' % (len(art), sum(f['span_support'] == 0 for f in art),
      sum(f['span_support'] == 1 for f in art), sum(f['straight'] >= 1 for f in art)))
print('  of them with ordinary sequence >= 500 bp on both sides of the palindrome: %d' % sum(f['flank_left'] >= 500 and f['flank_right'] >= 500 for f in art))
# sites of real structures: group reads that support each other
par = {r: r for r in F if F[r]['class'] != 'artefact_cut'}
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for A in par:
    for B in span[A]:
        if B in par: par[find(A)] = find(B)
    for B, bs, be, sd, s, e in cross[A]:
        if B in par:
            cb = F[B]['c']; pos = s + (cb - bs) if sd == '+' else s + (be - cb)
            if abs(pos - F[A]['c']) <= 100 and abs((F[B]['hi'] - F[B]['lo']) - (F[A]['hi'] - F[A]['lo'])) <= 3000: par[find(A)] = find(B)
sites = collections.defaultdict(list)
for r in par: sites[find(r)].append(r)
print('\nREAL structures: %d reads at %d sites' % (len(par), len(sites)))
for k, rs in sorted(sites.items(), key=lambda kv: -len(kv[1])):
    fs = [F[r] for r in rs]; med = lambda xs: sorted(xs)[len(xs) // 2]
    print('   site with %3d reads: kind %s, half-length %s bp, arm-to-arm identity %.2f, GC %.2f, read length %s, span_support (max) %d, reads stopping at the turn (median) %d' % (
        len(rs), collections.Counter(f['kind'] for f in fs).most_common(1)[0][0], '%d-%d' % (min(f['arm'] for f in fs), max(f['arm'] for f in fs)),
        med([f['idn'] for f in fs]), med([gc[r] for r in rs]), '%d-%d' % (min(f['len'] for f in fs), max(f['len'] for f in fs)),
        max(f['span_support'] for f in fs), med([f['straight'] for f in fs])))
json.dump(dict(fold=F, site={r: find(r) for r in par}), open(outp, 'w'))
