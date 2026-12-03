"""Step 3: look at the sequences of the reads that sit in the most dual-orientation pairs."""
import sys, json, collections, zlib
sys.path.insert(0, '.')
from common import *
import mappy
seqs = load_reads()
J = json.load(open('out/s1_dual_pairs.json'))
dual_reads = J['dual_reads']; cover = J['cover']
def gc(s): return (s.count('G') + s.count('C')) / max(1, len(s))
def cplx(s): return len(zlib.compress(s.encode(), 9)) / max(1, len(s))     # ~0.3 for random DNA, lower = repetitive
def top_kmers(s, k=6, n=3):
    c = collections.Counter(s[i:i+k] for i in range(len(s) - k + 1)); return [(a, b) for a, b in c.most_common(n)]
def self_rc(s):
    a = mappy.Aligner(seq=s, preset='map-ont', k=13, w=5)
    hits = [h for h in a.map(s) if h.strand == -1]
    return sorted(((h.q_st, h.q_en, h.r_st, h.r_en, round(h.mlen / h.blen, 3)) for h in hits), key=lambda x: x[0] - x[1])[:3]
print('read  len  #dual_pairs  GC  compress  self-revcomp hits (q_st,q_en,r_st,r_en,id)')
for r in cover[:40]:
    s = seqs[r]
    print(r, len(s), dual_reads[r], round(gc(s), 3), round(cplx(s), 3), self_rc(s))
print()
for r in cover[:6]:
    s = seqs[r]; print('>', r, len(s)); print(s[:400]); print('...'); print(s[-200:]); print('top 6-mers', top_kmers(s))
import random
random.seed(1)
allr = [r for r in seqs if len(seqs[r]) >= 1000]
print('\nbackground (random reads >= 1 kb): GC / compress quartiles')
def q(xs): xs = sorted(xs); n = len(xs); return [round(x, 3) for x in (xs[0], xs[n//4], xs[n//2], xs[3*n//4], xs[-1])]
samp = random.sample(allr, 2000)
print('GC', q([gc(seqs[r]) for r in samp]), 'compress', q([cplx(seqs[r]) for r in samp]))
print('dual reads GC', q([gc(seqs[r]) for r in dual_reads]), 'compress', q([cplx(seqs[r]) for r in dual_reads]))
