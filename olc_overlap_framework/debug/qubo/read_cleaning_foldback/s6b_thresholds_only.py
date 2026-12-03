"""Step 6b: would tighter overlap thresholds alone (no read removed) get rid of the dual-orientation pairs?

    python -I s6b_thresholds_only.py <ava.paf>
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
seqlen = {r: len(s) for r, s in load_reads().items()}
gc = json.load(open('out/s4_gc.json')); F = json.load(open('out/s5_foldback.json'))['fold']
fb = {r for r in F if F[r]['kind'] == 'foldback'}
ov = Overlaps(sys.argv[1])
print('%-62s %7s %7s %10s %10s %14s' % ('thresholds (all 13,843 reads kept)', 'arcs', 'pairs', 'dual pairs', 'dual reads', 'pairs w/o fold'))
for name, kw in (('package: overlap >= 1 kb, identity >= 0.92, end tolerance 1000', {}),
                 ('overlap >= 2 kb', dict(smin=2000)), ('overlap >= 3 kb', dict(smin=3000)), ('overlap >= 5 kb', dict(smin=5000)),
                 ('identity >= 0.95', dict(imin=0.95)), ('identity >= 0.97', dict(imin=0.97)),
                 ('end tolerance 300', dict(slop=300)), ('end tolerance 100', dict(slop=100)),
                 ('overlap >= 3 kb, identity >= 0.95, end tolerance 300', dict(smin=3000, imin=0.95, slop=300))):
    G = ov.build(graph_reads, **kw)
    P = collections.defaultdict(set)
    for u, v in G.edges(): P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
    dual = [p for p, o in P.items() if len(o) == 2]
    print('%-62s %7d %7d %10d %10d %14d' % (name, G.number_of_edges(), len(P), len(dual), len({r for p in dual for r in p}),
                                           sum(1 for p in dual if not (p & fb))))
