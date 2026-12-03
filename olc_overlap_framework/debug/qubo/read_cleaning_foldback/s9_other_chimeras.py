"""Step 9 (rough): signs of other chimeric reads, i.e. two different molecules joined (not fold-back).

    python -I s9_other_chimeras.py <ava.paf>

(a) GC switch: a read with >= 2 kb at GC < 0.24 (mitochondrial-like) and >= 2 kb at GC > 0.33 (nuclear-like), 1 kb windows.
(b) coverage gap: an interior point that no other read's overlap spans (overlaps trimmed by 200 bp at each end),
    although at least 2 other reads cover each side.  Reads >= 5 kb that are not fold-back.  At ~7x coverage a few
    such gaps happen by chance, so this is an upper bound, not a count of chimeras.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
import numpy as np
seqs = load_reads(); M = load_graph(); main = main_component_reads(M)
F = json.load(open('out/s5_foldback.json'))['fold']; gc = json.load(open('out/s4_gc.json'))
def gc_switch(s, w=1000):
    lo = hi = 0
    for i in range(0, len(s) - w + 1, w):
        g = (s.count('G', i, i + w) + s.count('C', i, i + w)) / w
        lo += g < 0.24; hi += g > 0.33
    return lo >= 2 and hi >= 2
sw = {r for r, s in seqs.items() if len(s) >= 4000 and gc_switch(s)}
print('(a) reads >= 4 kb with a mitochondrial-like part and a nuclear-like part: %d of %d; in the main component %d; of those fold-back %d' % (
    len(sw), sum(1 for s in seqs.values() if len(s) >= 4000), len(sw & main), len([r for r in sw & main if r in F])))
# mito-nuclear adjacencies explained by these reads
P = pair_orientations(M, main)
mix = [p for p in P if len({gc[r] < 0.27 for r in p}) == 2]
print('    adjacent pairs joining an AT-rich read and another read: %d; with a GC-switch read on one side: %d' % (len(mix), sum(1 for p in mix if p & sw)))
cand = {r for r in main if r not in F and len(seqs[r]) >= 5000}
cov = {r: np.zeros(len(seqs[r]) + 1, dtype=np.int32) for r in cand}
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(sys.argv[1]):
    if q == t or idn < 0.92: continue
    for r, s, e in ((q, qs, qe), (t, ts, te)):
        if r in cov and e - s > 600: cov[r][s + 200] += 1; cov[r][e - 200] -= 1
gap = set()
for r, d in cov.items():
    c = np.cumsum(d)[:-1]; L = len(c)
    z = np.where(c[500:L - 500] == 0)[0]
    if len(z) == 0: continue
    i = z[0] + 500; j = z[-1] + 500
    if c[:i].max() >= 2 and c[j + 1:].max() >= 2: gap.add(r)
print('(b) non-fold-back main reads >= 5 kb: %d; with an interior point no other read spans: %d (%.1f%%); of those with a GC switch: %d' % (
    len(cand), len(gap), 100 * len(gap) / len(cand), len(gap & sw)))
json.dump(dict(gc_switch=sorted(sw), coverage_gap=sorted(gap)), open('out/s9_other_chimeras.json', 'w'))
