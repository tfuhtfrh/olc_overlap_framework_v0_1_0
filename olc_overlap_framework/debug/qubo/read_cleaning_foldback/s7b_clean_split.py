"""Step 7b: rebuild the graph from the reads with fold-back reads cut at the turn (s7a), then rules 1, 2, 3.

    python -I s7b_clean_split.py <ava_split.paf> <reads_split.fa> <out.json> [graphml_dir]
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
paf, fa, outp = sys.argv[1:4]; gdir = sys.argv[4] if len(sys.argv) > 4 else None
seqlen = {}
for line in open(fa):
    if line[0] == '>': name = line[1:].strip()
    else: seqlen[name] = len(line.strip())
gc = json.load(open('out/s4_gc.json'))
F2, _ = find_foldback(paf)
fb2 = {r for r in F2 if F2[r]['kind'] == 'foldback'}
cut = set(json.load(open('out/s7a_split_table.json')))
print('reads', len(seqlen), '| still fold-back after cutting:', len(fb2), '(%d of them were cut once already)' % len(fb2 & cut),
      '| inverted repeat with spacer:', len(F2) - len(fb2))
ov = Overlaps(paf); allreads = set(seqlen)
R = Runner(ov, seqlen, gc, fb2, gdir); run = R.run
print('\n#### C: fold-back reads cut at the turn (longer side kept), then rules 1, 2, 3')
run('C0  cut only, package thresholds, no containment removal', allreads)
run('C1  cut, then rules 1, 2, 3 (>= 3 kb; contained 300; overlap >= 2 kb, 0.92, 1000)', allreads, lmin=3000, tol=300, smin=2000, tag='C1_cut_rules123')
run('C1p cut, then rules 1, 2, 3 at the package thresholds (>= 1 kb; contained 1000; overlap >= 1 kb, 0.92, 1000)', allreads, lmin=1000, tol=1000, tag='C1p_cut_pkg')
G = run('C2  cut, drop reads that are still fold-back, then rules 1, 2, 3 as C1', allreads, rule0=True, lmin=3000, tol=300, smin=2000, tag='C2_cut_drop_rules123')
run('C2p cut, drop reads that are still fold-back, then package thresholds as C1p', allreads, rule0=True, lmin=1000, tol=1000)
json.dump(R.res, open(outp, 'w'), indent=1)
# what are the dual pairs that remain in C2?
P = collections.defaultdict(set)
for u, v in G.edges(): P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
dual = [tuple(sorted(p)) for p, o in P.items() if len(o) == 2]
print('\nremaining dual pairs in C2:', len(dual))
for a, b in dual[:20]:
    print('  %s (%d bp, GC %.2f%s) -- %s (%d bp, GC %.2f%s)' % (a, seqlen[a], gc[a], ', self-inverted' if a in F2 else '', b, seqlen[b], gc[b], ', self-inverted' if b in F2 else ''))
