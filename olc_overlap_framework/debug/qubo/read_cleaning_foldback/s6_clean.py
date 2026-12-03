"""Step 6: apply the cleaning rules (no reference genome anywhere) and count what is left.

    python -I s6_clean.py <ava.paf> <out.json> [graphml_dir]

The graph is rebuilt from the all-vs-all PAF with the collaborator's own dovetail logic
(not part of this repository: identity = 1 - dv, aln_span = min(q span, t span), end tolerance "slop");
with the collaborator's list of contained reads and thresholds this reproduces the collaborator's graph (checked below).

Rule 0 (new): reads that align to their own reverse complement over >= 500 bp with the two arms touching ("fold-back").
        'drop' removes them.  (s7 does the better variant: cut at the turn and keep the longer arm.)
Rule 1: drop reads shorter than LMIN.  The other half of the rule ("almost as long as the whole result") has no
        meaning for a whole genome: the longest read is 171 kb of a 12 Mb genome.
Rule 2: if read B lies inside read A (A >= B: fully inside, flush with one end, or identical), drop B.
        B is inside A when one overlap (identity >= 0.92) leaves at most TOL bp of B uncovered at each end.
        Same length: the smaller name is kept.
Rule 3: keep an overlap only if aln_span >= SMIN, identity >= IMIN, end tolerance <= SLOP.  At the package's own values
        (1000, 0.92, 1000) this is what the collaborator's builder already does.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
ava, outp = sys.argv[1], sys.argv[2]; gdir = sys.argv[3] if len(sys.argv) > 3 else None
M = load_graph()
graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
seqlen = {r: len(s) for r, s in load_reads().items()}
gc = json.load(open('out/s4_gc.json')); F = json.load(open('out/s5_foldback.json'))['fold']
foldback = {r for r in F if F[r]['kind'] == 'foldback'}
ov = Overlaps(ava)
print('dovetail candidate rows', len(ov.E), '| containment candidates', len(ov.C), flush=True)
allreads = {r for r in seqlen if seqlen[r] >= 500}
# check: collaborator's read set + thresholds -> collaborator's graph
G0 = ov.build(graph_reads)
a = set(G0.edges()); b = {(u, v) for u, v in M.edges() if u[:-1] != v[:-1]}
print('CHECK rebuild vs collaborator graph: arcs mine %d, theirs %d, common %d' % (len(a), len(b), len(a & b)))
print('fold-back reads: %d of all %d reads >= 500 bp; %d of the %d reads in the collaborator graph' % (
    len(foldback & allreads), len(allreads), len(foldback & graph_reads), len(graph_reads)))
R = Runner(ov, seqlen, gc, foldback, gdir); run = R.run
print('\n#### A: on the collaborator graph (its own list of contained reads stays removed)')
run('A0  collaborator graph as it is', graph_reads)
run('A1  + rule 1 (>= 2 kb)', graph_reads, lmin=2000)
run('A1  + rule 1 (>= 3 kb)', graph_reads, lmin=3000)
run('A1  + rule 1 (>= 5 kb)', graph_reads, lmin=5000)
run('A2  + rules 1, 2 (>= 3 kb; contained, <= 300 bp uncovered)', graph_reads, lmin=3000, tol=300)
run('A2  + rules 1, 2 (>= 3 kb; contained, <= 1000 bp uncovered)', graph_reads, lmin=3000, tol=1000)
run('A3  + rules 1, 2, 3 (>= 3 kb; contained 300; overlap >= 2 kb, identity >= 0.92, end tolerance 1000)', graph_reads, lmin=3000, tol=300, smin=2000, tag='A3_rules123')
run('A3s + rules 1, 2, 3 strict (>= 5 kb; contained 1000; overlap >= 3 kb, identity >= 0.95, end tolerance 300)', graph_reads, lmin=5000, tol=1000, smin=3000, imin=0.95, slop=300)
run('A4  rule 0 only (drop fold-back reads)', graph_reads, rule0=True, tag='A4_rule0')
run('A5  rules 0, 1, 2, 3 (as A3 plus rule 0)', graph_reads, rule0=True, lmin=3000, tol=300, smin=2000, tag='A5_rules0123')
print('\n#### B: from all reads >= 500 bp; containment decided by rule 2 only (the collaborator list is not used)')
run('B1  rules 1, 2, 3 (>= 3 kb; contained 300; overlap >= 2 kb, 0.92, 1000)', allreads, lmin=3000, tol=300, smin=2000, tag='B1_rules123')
run('B1p rules 1, 2, 3 at the package thresholds (>= 1 kb; contained 1000; overlap >= 1 kb, 0.92, 1000)', allreads, lmin=1000, tol=1000)
run('B2  rule 0 (drop) first, then rules 1, 2, 3 as B1', allreads, rule0=True, lmin=3000, tol=300, smin=2000, tag='B2_rules0123')
run('B2p rule 0 (drop) first, then package thresholds as B1p', allreads, rule0=True, lmin=1000, tol=1000)
json.dump(R.res, open(outp, 'w'), indent=1)
