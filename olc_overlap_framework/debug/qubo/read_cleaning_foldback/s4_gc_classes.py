"""Step 4: GC content of the reads (reference-free organelle marker: yeast mtDNA is ~17% GC, nuclear ~38%)."""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
import networkx as nx
seqs = load_reads(); M = load_graph()
main = main_component_reads(M)
gc = {r: (s.count('G') + s.count('C')) / max(1, len(s)) for r, s in seqs.items()}
J = json.load(open('out/s1_dual_pairs.json')); dual_reads = set(J['dual_reads']); pairs = J['dual_pairs']
def hist(rs, w=0.05):
    c = collections.Counter(min(int(gc[r] / w), 11) for r in rs)
    return ' '.join('%d' % c.get(i, 0) for i in range(12))
print('GC bins of width 0.05 from 0 (last bin = 0.55+)')
print('all reads >= 1 kb     :', hist([r for r in seqs if len(seqs[r]) >= 1000]))
print('graph reads (13,843)  :', hist({d['physical_read'] for _, d in M.nodes(data=True)}))
print('main component (5,612):', hist(main))
print('dual reads (999)      :', hist(dual_reads))
AT = lambda r: gc[r] < 0.27
print('main: AT-rich (GC<0.27) reads', sum(AT(r) for r in main), 'bases', sum(len(seqs[r]) for r in main if AT(r)),
      '| other reads', sum(not AT(r) for r in main), 'bases', sum(len(seqs[r]) for r in main if not AT(r)))
print('dual reads AT-rich:', sum(AT(r) for r in dual_reads), '/', len(dual_reads))
c = collections.Counter((AT(p['a']), AT(p['b'])) for p in pairs)
print('dual pairs by (longer AT-rich, shorter AT-rich):', dict(c))
# the mirror-closed SCC
G = nx.DiGraph(M); sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
big = sccs[0]; br = {x[:-1] for x in big}
print('largest SCC: oriented vertices', len(big), 'reads', len(br), 'both faces inside', sum(1 for r in br if r + '+' in big and r + '-' in big),
      '| AT-rich reads in it', sum(AT(r) for r in br))
print('next SCC sizes', [len(s) for s in sccs[1:8]])
# adjacency between classes in main
P = pair_orientations(M, main)
c2 = collections.Counter((AT(a), AT(b)) for a, b in (sorted(p, key=AT) for p in P))
print('adjacent pairs in main by class (False = GC>=0.27):', dict(c2))
json.dump({r: round(g, 4) for r, g in gc.items()}, open('out/s4_gc.json', 'w'))
