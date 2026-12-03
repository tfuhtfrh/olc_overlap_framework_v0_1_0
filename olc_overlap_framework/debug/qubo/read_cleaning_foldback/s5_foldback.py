"""Step 5: which reads match their own reverse complement (fold-back / inverted repeat), and is the turning point real?

    python -I s5_foldback.py <ava.paf>

A read that reads X then rc(X) aligns to itself on the - strand, with the two arms meeting at a centre c.
For each such read we then ask the other reads:
  cross = other reads with one alignment running through c (at least 500 bp on each side)        -> the turn is in them too
  clip  = other reads whose alignment stops within 300 bp of c while they themselves continue    -> they go straight on
          for 500 bp or more
A turn that no other read crosses and that other reads run past is a chimeric join made during sequencing, not genome.
"""
import sys, gzip, json, collections
sys.path.insert(0, '.')
from common import *
ava = sys.argv[1]
M = load_graph(); main = main_component_reads(M)
gc = json.load(open('out/s4_gc.json')); J = json.load(open('out/s1_dual_pairs.json'))
dual_reads = set(J['dual_reads'])
L = {}
selfhits = collections.defaultdict(list); hits_on = collections.defaultdict(list)   # target -> [(q, qlen, qs, qe, strand, ts, te, id)]
n = 0
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
    n += 1; L[q] = ql; L[t] = tl
    if q == t:
        if sd == '-': selfhits[q].append((qs, qe, ts, te, idn))
        continue
    hits_on[t].append((q, ql, qs, qe, sd, ts, te, idn))
    hits_on[q].append((t, tl, ts, te, sd, qs, qe, idn))
print('rows', n, 'reads with any hit', len(L))

# ---- self reverse-complement structure
fold = {}
for r, hs in selfhits.items():
    best = None
    for qs, qe, ts, te, idn in hs:
        if qe - qs < 500: continue
        c = (qs + qe + ts + te) / 4.0                      # centre of the palindrome
        lo, hi = min(qs, ts), max(qe, te)                  # palindromic span on the read
        arm = (hi - lo) / 2.0
        gap = max(0, max(qs, ts) - min(qe, te))            # spacer between the two arms (0 = arms touch)
        rec = dict(c=round(c), lo=lo, hi=hi, arm=round(arm), gap=gap, idn=round(idn, 4), frac=round((hi - lo) / L[r], 3))
        if best is None or rec['hi'] - rec['lo'] > best['hi'] - best['lo']: best = rec
    if best: fold[r] = best
kinds = collections.Counter()
for r, b in fold.items():
    b['kind'] = 'foldback' if b['gap'] <= 300 else 'inverted_repeat_with_spacer'
    kinds[b['kind']] += 1
print('reads >= 500 bp with a self reverse-complement alignment >= 500 bp:', len(fold), dict(kinds))

def tab(name, rs):
    rs = list(rs); fb = [r for r in rs if r in fold and fold[r]['kind'] == 'foldback']
    ir = [r for r in rs if r in fold and fold[r]['kind'] != 'foldback']
    print('  %-34s reads %6d  fold-back %5d (%.1f%%)  inverted repeat with spacer %4d' % (name, len(rs), len(fb), 100 * len(fb) / max(1, len(rs)), len(ir)))
    return fb
allr = [r for r in L if L[r] >= 1000]
AT = lambda r: gc[r] < 0.27
tab('all reads >= 1 kb', allr)
tab('  AT-rich (GC < 0.27)', [r for r in allr if AT(r)]); tab('  others', [r for r in allr if not AT(r)])
tab('main component', main)
tab('  AT-rich', [r for r in main if AT(r)]); tab('  others', [r for r in main if not AT(r)])
tab('dual-orientation reads', dual_reads)
tab('main, not dual', main - dual_reads)
fb_all = [r for r in fold if fold[r]['kind'] == 'foldback']
def q(xs): xs = sorted(xs); n = len(xs); return [xs[0], xs[n//4], xs[n//2], xs[3*n//4], xs[-1]] if xs else []
print('fold-back reads: fraction of the read inside the palindrome', q([fold[r]['frac'] for r in fb_all]),
      '| arm length', q([fold[r]['arm'] for r in fb_all]), '| arm identity', q([fold[r]['idn'] for r in fb_all]))
print('  centre position / read length', q([round(fold[r]['c'] / L[r], 2) for r in fb_all]))

# ---- is the turning point supported by other reads?
def junction(r):
    c = fold[r]['c']; cross = set(); clip = set()
    for q_, ql, qs, qe, sd, ts, te, idn in hits_on[r]:
        if ts <= c - 500 and te >= c + 500: cross.add(q_); continue
        # alignment ends at the centre coming from the left: target end te ~ c; does the query continue?
        if abs(te - c) <= 300 and te - ts >= 500:
            over = (ql - qe) if sd == '+' else qs
            if over >= 500: clip.add(q_)
        if abs(ts - c) <= 300 and te - ts >= 500:
            over = qs if sd == '+' else (ql - qe)
            if over >= 500: clip.add(q_)
    return len(cross), len(clip - cross)
jc = collections.Counter(); jrec = {}
for r in fb_all:
    cr, cl = junction(r); jrec[r] = (cr, cl)
    jc['crossed by >=2 reads' if cr >= 2 else 'crossed by 1 read' if cr == 1 else
       'not crossed, >=2 reads run past' if cl >= 2 else 'not crossed, 1 read runs past' if cl == 1 else 'no other read reaches the turn'] += 1
print('turning point of the fold-back reads, judged by the other reads:')
for k, v in jc.most_common(): print('   %-36s %d' % (k, v))
jm = collections.Counter()
for r in fb_all:
    if r in main:
        cr, cl = jrec[r]
        jm['crossed' if cr >= 1 else 'run past' if cl >= 1 else 'nothing'] += 1
print('  same, main component only:', dict(jm))
# control: random interior points of non-fold reads
import random; random.seed(7)
ctrl = collections.Counter()
for r in random.sample([r for r in main if r not in fold and L[r] >= 3000], 800):
    fold_tmp = fold.get(r); fold[r] = dict(c=random.randint(1000, L[r] - 1000))
    cr, cl = junction(r); del fold[r]
    ctrl['crossed' if cr >= 1 else 'run past' if cl >= 1 else 'nothing'] += 1
print('  control, random interior point of 800 main reads without self-inversion:', dict(ctrl))

# ---- explain each dual pair
pair_kind = collections.Counter(); 
for p in J['dual_pairs']:
    a, b = p['a'], p['b']
    fa, fb_ = fold.get(a, {}).get('kind'), fold.get(b, {}).get('kind')
    k = 'both reads self-inverted' if fa and fb_ else 'one read self-inverted' if fa or fb_ else 'neither'
    pair_kind[k] += 1
print('dual pairs:', dict(pair_kind))
json.dump(dict(fold=fold, junction=jrec), open('out/s5_foldback.json', 'w'))
