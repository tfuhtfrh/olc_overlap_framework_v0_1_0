"""Step 5d: is there a sequencing adapter at the turning point of the fold-back reads?
Search the ONT ligation adapter (top strand AATGTACTTCGTTCAGTTACGTATTGCT, both orientations, edit distance <= 6 of 28)
in the 500 bp around the centre, and for comparison in a 500 bp window a quarter of the way into the same read, and at
the read start (first 150 bp), where a normal read carries its own adapter if it was not trimmed."""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
import edlib
F = json.load(open('out/s5_foldback.json'))['fold']; gc = json.load(open('out/s4_gc.json'))
seqs = load_reads()
AD = 'AATGTACTTCGTTCAGTTACGTATTGCT'; ADS = (AD, rc(AD))
def has(s, k=6):
    return any(edlib.align(a, s, mode='HW', task='distance', k=k)['editDistance'] != -1 for a in ADS) if len(s) >= 28 else False
def best(s):
    return min((edlib.align(a, s, mode='HW', task='distance', k=12)['editDistance'] for a in ADS if len(s) >= 28), key=lambda d: 99 if d == -1 else d, default=-1)
c = collections.Counter()
for r, b in F.items():
    if b['kind'] != 'foldback' or b['frac'] < 0.8: continue
    s = seqs[r]; L = len(s)
    if L < 2000: continue
    cls = 'AT' if gc[r] < 0.27 else 'other'
    m = b['c']; c[cls, 'n'] += 1
    c[cls, 'centre'] += has(s[max(0, m - 250): m + 250])
    c[cls, 'quarter'] += has(s[L // 4 - 250: L // 4 + 250])
    c[cls, 'start150'] += has(s[:150]); c[cls, 'end150'] += has(s[-150:])
lin = collections.Counter()
import random; random.seed(2)
for r in random.sample([r for r in seqs if r not in F and len(seqs[r]) >= 2000], 2000):
    s = seqs[r]; L = len(s); lin['n'] += 1
    lin['middle'] += has(s[L // 2 - 250: L // 2 + 250]); lin['start150'] += has(s[:150]); lin['end150'] += has(s[-150:])
for cls in ('AT', 'other'):
    n = c[cls, 'n']
    print('fold-back reads (%s, >= 2 kb, palindrome >= 80%% of read): n = %d ; adapter found at centre %d (%.1f%%), at quarter point %d (%.1f%%), in first 150 bp %d, in last 150 bp %d' % (
        cls, n, c[cls, 'centre'], 100 * c[cls, 'centre'] / n, c[cls, 'quarter'], 100 * c[cls, 'quarter'] / n, c[cls, 'start150'], c[cls, 'end150']))
print('linear reads (random 2,000, >= 2 kb): adapter at middle %d (%.1f%%), in first 150 bp %d, in last 150 bp %d' % (
    lin['middle'], 100 * lin['middle'] / lin['n'], lin['start150'], lin['end150']))
# show three centres
k = 0
for r, b in sorted(F.items(), key=lambda kv: -kv[1]['arm']):
    if b['kind'] == 'foldback' and b['frac'] > 0.9 and len(seqs[r]) > 8000:
        m = b['c']; print('>%s len %d centre %d' % (r, len(seqs[r]), m)); print(seqs[r][m - 120: m + 120]); k += 1
        if k == 4: break
