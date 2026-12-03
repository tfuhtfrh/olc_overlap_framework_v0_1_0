"""CBS1190 main component: what do the reads that keep both faces look like?"""
import sys, json, collections, statistics as st
sys.path.insert(0, sys.argv[1])
import networkx as nx
G = nx.read_graphml(sys.argv[2]); L = json.load(open(sys.argv[3])); both = set(L['both'])
phys = lambda v: v[:-1]
par = collections.defaultdict(set); ident = collections.defaultdict(list); span = collections.defaultdict(list)
for u, v, d in G.edges(data=True):
    a, b = phys(u), phys(v)
    par[(min(a, b), max(a, b))].add(u[-1] == v[-1])
    ident[a].append(float(d['identity'])); ident[b].append(float(d['identity']))
    span[a].append(float(d['aln_span'])); span[b].append(float(d['aln_span']))
nb = collections.defaultdict(set); dbl = collections.defaultdict(set); opp = collections.defaultdict(set); same = collections.defaultdict(set)
for (a, b), s in par.items():
    for x, y in ((a, b), (b, a)):
        nb[x].add(y)
        if len(s) == 2: dbl[x].add(y)
        elif True in s: same[x].add(y)
        else: opp[x].add(y)
reads = sorted(nb)
print('reads', len(reads), 'read pairs', len(par), 'pairs overlapping in both relative orientations', sum(len(s) == 2 for s in par.values()))
hasdbl = [r for r in reads if dbl[r]]
print('reads in at least one such pair', len(hasdbl), '; of the %d both-face reads: %d' % (len(both), sum(1 for r in both if dbl[r])))
frac = {r: len(dbl[r]) / len(nb[r]) for r in reads}
for name, S in (('both-face reads', both), ('other reads', set(reads) - both)):
    S = sorted(S); f = [frac[r] for r in S]; dg = [len(nb[r]) for r in S]
    print(name, len(S), 'neighbours median', st.median(dg), 'share of neighbours overlapped in both orientations: median %.2f, >=0.5 for %d, >=0.9 for %d, 0 for %d' % (
        st.median(f), sum(x >= 0.5 for x in f), sum(x >= 0.9 for x in f), sum(x == 0 for x in f)),
        'median identity %.4f' % st.median([st.median(ident[r]) for r in S]), 'median aln_span %.0f' % st.median([st.median(span[r]) for r in S]))
mixed = [r for r in both if not dbl[r]]
print('both-face reads without any double pair (pure same/opposite mix)', len(mixed))
# how concentrated: do the double pairs form a few dense clusters?
D = nx.Graph(); D.add_edges_from(k for k, s in par.items() if len(s) == 2)
cc = sorted((len(c) for c in nx.connected_components(D)), reverse=True)
print('graph of double pairs:', D.number_of_nodes(), 'reads,', D.number_of_edges(), 'pairs, components', len(cc), 'largest', cc[:8])
