"""Step 5b: are the turning points of the fold-back reads part of the genome?

    python -I s5b_turning_points.py <ava.paf>

For every fold-back read A (centre c) the other reads that reach c fall into three groups:
  same_turn : a fold-back read whose own centre lands within 300 bp of c        (turns at the same place)
  cross     : any other read with one alignment through c (>= 500 bp each side)
  straight  : a read WITHOUT any self reverse-complement alignment whose alignment stops within 300 bp of c although
              the read goes on >= 500 bp  (it does not turn; fold-back reads are not counted here because one that
              turns a little further on would look the same)
If the genome itself were palindromic at c, no read could go straight on.
Control: the same counts at a random interior point of reads that are not fold-back.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
ava = sys.argv[1]
F = json.load(open('out/s5_foldback.json'))['fold']; gc = json.load(open('out/s4_gc.json'))
M = load_graph(); main = main_component_reads(M)
fb = {r for r in F if F[r]['kind'] == 'foldback'}
on = collections.defaultdict(list); L = {}
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
    L[q] = ql; L[t] = tl
    if q == t: continue
    if t in fb: on[t].append((q, ql, qs, qe, sd, ts, te))
    if q in fb: on[q].append((t, tl, ts, te, sd, qs, qe))
def classify(r):
    c = F[r]['c']; same = set(); cross = set(); straight = set()
    for b, bl, bs, be, sd, s, e in on[r]:
        if s <= c - 500 and e >= c + 500:
            if b in fb:
                cb = F[b]['c']                                  # where does B's centre land on r?
                pos = s + (cb - bs) if sd == '+' else s + (be - cb)
                if abs(pos - c) <= 300: same.add(b); continue
            cross.add(b); continue
        for end, tpos in (('R', e), ('L', s)):
            if abs(tpos - c) <= 300 and e - s >= 500:
                over = ((bl - be) if sd == '+' else bs) if end == 'R' else (bs if sd == '+' else (bl - be))
                if over >= 500 and b not in F: straight.add(b)
    return len(same), len(cross - same), len(straight - same - cross)
res = {r: classify(r) for r in fb}
res_fb = dict(res)
def table(name, rs):
    c = collections.Counter()
    for r in rs:
        s, x, st = res[r]
        c[('straight>=2' if st >= 2 else 'straight=1' if st == 1 else 'straight=0',
           'same_turn>=1' if s else 'cross_only' if x else 'none')] += 1
    n = len(rs)
    print('%s  (n = %d)' % (name, n))
    for k in sorted(c): print('    %-12s %-13s %5d  %.1f%%' % (k[0], k[1], c[k], 100 * c[k] / max(1, n)))
    any_straight = sum(v for k, v in c.items() if k[0] != 'straight=0')
    no_info = c[('straight=0', 'none')]
    print('    => at least one read goes straight on: %d (%.1f%% of all, %.1f%% of those reached by any read)' % (
        any_straight, 100 * any_straight / max(1, n), 100 * any_straight / max(1, n - no_info)))
AT = lambda r: gc[r] < 0.27
table('fold-back reads, AT-rich (mitochondrial-like)', [r for r in fb if AT(r)])
table('fold-back reads, others (nuclear-like)', [r for r in fb if not AT(r)])
table('fold-back reads in the main component, AT-rich', [r for r in fb if AT(r) and r in main])
table('fold-back reads in the main component, others', [r for r in fb if not AT(r) and r in main])
# control
import random; random.seed(11)
lin = [r for r in L if r not in F and L[r] >= 3000 and r in main]
on_c = collections.defaultdict(list); pick = {}
for cls, name in ((True, 'AT-rich'), (False, 'others')):
    cand = [r for r in lin if AT(r) == cls]; samp = random.sample(cand, min(400, len(cand)))
    for r in samp: pick[r] = random.randint(1000, L[r] - 1000)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
    if q == t: continue
    if t in pick: on_c[t].append((q, ql, qs, qe, sd, ts, te))
    if q in pick: on_c[q].append((t, tl, ts, te, sd, qs, qe))
for r, c in pick.items(): F[r] = dict(c=c); on[r] = on_c[r]
for r in pick: res[r] = classify(r)
for r in pick: del F[r]
table('CONTROL random interior point, linear main reads, AT-rich', [r for r in pick if AT(r)])
table('CONTROL random interior point, linear main reads, others', [r for r in pick if not AT(r)])
# sites: group fold-back reads that share a turn (union-find over same_turn)
par = {r: r for r in fb}
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for r in fb:
    c = F[r]['c']
    for b, bl, bs, be, sd, s, e in on[r]:
        if b in fb and s <= c - 500 and e >= c + 500:
            cb = F[b]['c']; pos = s + (cb - bs) if sd == '+' else s + (be - cb)
            if abs(pos - c) <= 300: par[find(r)] = find(b)
sites = collections.Counter(find(r) for r in fb)
sz = sorted(sites.values(), reverse=True)
print('turning sites (fold-back reads grouped when they turn at the same place):', len(sz), 'sites; largest', sz[:15],
      '; reads in sites of size 1:', sum(1 for x in sz if x == 1), ', size 2-5:', sum(x for x in sz if 2 <= x <= 5), ', size > 5:', sum(x for x in sz if x > 5))
json.dump(dict(res=res, site={r: find(r) for r in fb}), open('out/s5b_turning_points.json', 'w'))
