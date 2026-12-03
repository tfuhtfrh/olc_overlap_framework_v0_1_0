import sys, json, gzip, re
import networkx as nx, numpy as np
C = sys.argv[1]; RES = sys.argv[2]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
T = {x['id']: x for x in json.load(open(C + '/truth.json'))}
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v for i, v in enumerate(R)}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = {v[:-1]: d['length'] for v, d in G.nodes(data=True)}
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def st(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']:
            c = [x for x in f if x.startswith('cg:Z:')][0][5:]
            s = dict(X=0, I=0, D=0, Iev=0, Dev=0)
            for n, op in cg.findall(c):
                n = int(n)
                if op in 'XID': s[op] += n
                if op == 'I': s['Iev'] += 1
                if op == 'D': s['Dev'] += 1
            return s
for u, v, d in G.edges(data=True): d.update(st(d, u, v))
def lab(v): return '%d%s' % (pos[v[:-1]], '' if v[-1] == rori[v[:-1]] else "'")
def node(p, rev=False): return flip(byp[p]) if rev else byp[p]
P = json.load(open(RES))['path']
# orient the path so that the long tail 49..143 is forward
if lab(P[0]).endswith("'") and lab(P[-1]) == '48': P = [flip(v) for v in reversed(P)]
print('path:', ' '.join(lab(v) for v in P))
Pe = set(zip(P, P[1:])); Re = set(zip(R, R[1:]))
norm = lambda e: min(e, (flip(e[1]), flip(e[0])))
Pn = {norm(e) for e in Pe}; Rn = {norm(e) for e in Re}
def show(e, k, b):
    u, v = e; d = G[u][v]
    s = d['matching_bases'] - k * d['X'] - b * d['overlap_span']
    return '%-10s overlap=%6d  M=%6d  subs=%3d  ins=%3d(%d ev) del=%3d(%d ev)  identity=%.4f  baseW=%6d  score(k=%d)=%8.1f' % (
        lab(u) + '->' + lab(v), d['overlap_span'], d['matching_bases'], d['X'], d['I'], d['Iev'], d['D'], d['Dev'], d['identity'], d['weight'], k, s), s
for k, b in ((199, 0.9476), (499, 0.87)):
    print('\n== k=%d beta=%.4f' % (k, b))
    tot = 0
    print('edges only in optimum:')
    for e in sorted(Pn - Rn, key=lambda e: pos[e[1][:-1]]):
        # print in path direction
        e2 = e if e in Pe else (flip(e[1]), flip(e[0]))
        t, s = show(e2, k, b); print('  ', t); tot += s
    print('edges only in reference:')
    for e in sorted(Rn - Pn, key=lambda e: pos[e[1][:-1]]):
        t, s = show(e, k, b); print('  ', t); tot -= s
    print('sum(optimum-only) - sum(reference-only) = %.1f' % tot)
# clean-flip alternative and partial alternatives, value differences vs reference (edge terms only; all use 144 reads)
def val(path, k, b):
    return sum(G[u][v]['matching_bases'] - k * G[u][v]['X'] - b * G[u][v]['overlap_span'] for u, v in zip(path, path[1:]))
alts = {
 'reference 0..143': R,
 'optimum': P,
 'whole block 0-48 flipped (48..0 reversed, then 49..)': [node(p, True) for p in range(48, -1, -1)] + [node(p) for p in range(49, 144)],
 'reference but 22-24 flipped': [node(p) for p in range(0, 22)] + [node(p, True) for p in (24, 23, 22)] + [node(p) for p in range(25, 144)],
 'reference but 18-27 swapped with partners (0..17, 27..18 rev, 28..)': [node(p) for p in range(0, 18)] + [node(p, True) for p in range(27, 17, -1)] + [node(p) for p in range(28, 144)],
}
for k, b in ((199, 0.9476), (499, 0.87)):
    print('\n== path values minus reference, k=%d' % k)
    for n, pth in alts.items():
        ok = all(G.has_edge(u, v) for u, v in zip(pth, pth[1:]))
        print('  %-70s %s' % (n, ('%.1f' % (val(pth, k, b) - val(R, k, b))) if ok else 'missing edge: ' + ', '.join(lab(u) + '->' + lab(v) for u, v in zip(pth, pth[1:]) if not G.has_edge(u, v))))
# true coordinates
print('\ntrue coordinates (relative to region start):')
s0 = min(x['start'] for x in T.values())
for a, b in ((0, 17), (18, 21), (22, 24), (25, 27), (28, 48), (49, 143), (0, 48)):
    st_ = min(T[byp[p][:-1]]['start'] for p in range(a, b + 1)) - s0; en = max(T[byp[p][:-1]]['end'] for p in range(a, b + 1)) - s0
    print('  reads %3d-%3d: %7d - %7d  (%d bp)' % (a, b, st_, en, en - st_))
for p in (0, 17, 18, 21, 22, 23, 24, 25, 27, 28, 48, 49):
    x = T[byp[p][:-1]]; print('  read %d: %d-%d len %d strand %s' % (p, x['start'] - s0, x['end'] - s0, L[byp[p][:-1]], x['strand']))
