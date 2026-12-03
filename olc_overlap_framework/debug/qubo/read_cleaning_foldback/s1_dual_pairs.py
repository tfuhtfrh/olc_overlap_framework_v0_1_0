"""Step 1: which read pairs overlap in both relative orientations, and where on the reads the two overlaps sit."""
import sys, json, collections, statistics as st
sys.path.insert(0, '.')
from common import *
M = load_graph()
main = main_component_reads(M)
rows = paf_rows(M)
L = {d['physical_read']: d['length'] for _, d in M.nodes(data=True)}
P = pair_orientations(M, main)
dual = {p: o for p, o in P.items() if o['same'] and o['opp']}
dual_reads = collections.Counter(r for p in dual for r in p)
print('main reads', len(main), 'adjacent pairs', len(P), 'dual pairs', len(dual), 'dual reads', len(dual_reads))

def q(xs): 
    xs = sorted(xs); n = len(xs)
    return [xs[0], xs[n//4], xs[n//2], xs[3*n//4], xs[-1]] if xs else []
print('read length  main all :', q([L[r] for r in main]))
print('read length  dual     :', q([L[r] for r in dual_reads]))
print('dual reads by #dual pairs:', q(list(dual_reads.values())))
# how many reads cover the dual pairs (vertex cover greedy)
deg = collections.Counter(dual_reads); edges = set(dual); cover = []
adj = collections.defaultdict(set)
for p in dual:
    a, b = tuple(p); adj[a].add(b); adj[b].add(a)
while any(adj.values()):
    r = max(adj, key=lambda x: len(adj[x])); cover.append(r)
    for s in list(adj[r]): adj[s].discard(r)
    adj[r] = set()
print('greedy vertex cover of dual pairs:', len(cover), 'reads; top 50 cover',
      sum(1 for p in dual if p & set(cover[:50])), 'pairs; top 100:', sum(1 for p in dual if p & set(cover[:100])),
      'top 200:', sum(1 for p in dual if p & set(cover[:200])))

# geometry: interval of each read used by the + row(s) and the - row(s)
def iv(row, read):
    d = rows[row]
    return (d['qstart'], d['qend']) if d['q'] == read else (d['tstart'], d['tend'])
def ovl(a, b): return max(0, min(a[1], b[1]) - max(a[0], b[0]))
cls = collections.Counter(); recs = []
for p, o in dual.items():
    a, b = sorted(p, key=lambda r: -L[r])        # a = longer
    rs, ro = max(o['same'], key=lambda r: rows[r]['aln_span']), max(o['opp'], key=lambda r: rows[r]['aln_span'])
    ia_s, ia_o, ib_s, ib_o = iv(rs, a), iv(ro, a), iv(rs, b), iv(ro, b)
    fa = ovl(ia_s, ia_o) / min(ia_s[1]-ia_s[0], ia_o[1]-ia_o[0])    # do the two overlaps use the same part of a?
    fb = ovl(ib_s, ib_o) / min(ib_s[1]-ib_s[0], ib_o[1]-ib_o[0])
    key = ('a_same_region' if fa > 0.5 else 'a_diff_region', 'b_same_region' if fb > 0.5 else 'b_diff_region')
    cls[key] += 1
    recs.append(dict(a=a, b=b, la=L[a], lb=L[b], same=[rows[rs]['identity'], rows[rs]['aln_span'], ia_s, ib_s],
                     opp=[rows[ro]['identity'], rows[ro]['aln_span'], ia_o, ib_o], fa=round(fa, 3), fb=round(fb, 3)))
print('where the same-strand and opposite-strand overlaps sit (a = longer read):')
for k, v in cls.most_common(): print('  ', k, v)
print('aln_span  same rows:', q([r['same'][1] for r in recs]), ' opp rows:', q([r['opp'][1] for r in recs]))
print('identity  same rows:', q([r['same'][0] for r in recs]), ' opp rows:', q([r['opp'][0] for r in recs]))
allrows_main = [d for d in rows.values() if d['q'] in main and d['t'] in main]
print('all main rows: aln_span', q([d['aln_span'] for d in allrows_main]), 'identity', q([d['identity'] for d in allrows_main]))
print('min(len a, len b) dual:', q([r['lb'] for r in recs]), ' all pairs:', q([min(L[x] for x in p) for p in P]))
json.dump(dict(dual_pairs=recs, dual_reads=dict(dual_reads), cover=cover), open('out/s1_dual_pairs.json', 'w'))
