"""Post-processing idea: scan every segment reversal (2-opt on the bidirected graph) of a layout and list the ones the data cannot rule out."""
import sys, json, gzip, re, math
import networkx as nx, numpy as np
C = sys.argv[1]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def st(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']:
            c = [x for x in f if x.startswith('cg:Z:')][0][5:]
            return sum(int(n) for n, op in cg.findall(c) if op == 'X') + sum(1 for n, op in cg.findall(c) if op in 'ID' and int(n) >= 2)
for u, v, d in G.edges(data=True): d['diff'] = st(d, u, v)
K = 199.0
raw = {(u, v): d['matching_bases'] - K * d['diff'] for u, v, d in G.edges(data=True)}
beta = float(np.median([raw[(u, v)] / d['overlap_span'] for u, v, d in G.edges(data=True)]))
sc = {e: raw[e] - beta * G[e[0]][e[1]]['overlap_span'] for e in raw}
rate = sum(d['diff'] for u, v, d in G.edges(data=True) if abs(pos[u[:-1]] - pos[v[:-1]]) == 1 and (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]])) / sum(d['overlap_span'] for u, v, d in G.edges(data=True) if abs(pos[u[:-1]] - pos[v[:-1]]) == 1 and (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]]))
def lab(v): return '%d%s' % (pos[v[:-1]], '' if v[-1] == rori[v[:-1]] else "'")
P = R; n = len(P); moves = []
for i in range(n):
    for j in range(i, n):
        if i == 0 and j == n - 1: continue
        old = []; new = []
        if i > 0: old.append((P[i - 1], P[i])); new.append((P[i - 1], flip(P[j])))
        if j < n - 1: old.append((P[j], P[j + 1])); new.append((flip(P[i]), P[j + 1]))
        if i == j and i not in (0, n - 1): continue
        if all(e in sc for e in new):
            dF = sum(sc[e] for e in new) - sum(sc[e] for e in old)
            dn = sum(G[u][v]['diff'] for u, v in new); do = sum(G[u][v]['diff'] for u, v in old)
            bn = sum(G[u][v]['overlap_span'] for u, v in new); bo = sum(G[u][v]['overlap_span'] for u, v in old)
            moves.append((dF, i, j, dn, bn, do, bo))
print('beta=%.4f; same-copy difference rate %.2f per 10 kb; valid segment reversals of the reference layout: %d of %d possible' % (beta, rate * 1e4, len(moves), n * (n + 1) // 2 - 1))
moves.sort(reverse=True)
amb = 0
for dF, i, j, dn, bn, do, bo in moves:
    # can noise explain it? excess differences of the reversed junctions over what read noise predicts on the same number of bases
    exp = rate * bn; z = (dn - exp) / math.sqrt(max(exp, 1e-9))
    tag = 'cannot be ruled out' if z < 2 else 'ruled out'
    amb += z < 2
    if dF > -3000 or z < 2:
        print('  reverse reads %3d-%3d (%3d reads)  dF=%+8.1f  new junctions: %2d differences in %6d bp (noise alone predicts %.1f, z=%+.1f)  old junctions: %2d in %6d bp  -> %s' % (i, j, j - i + 1, dF, dn, bn, exp, z, do, bo, tag))
print('reversals that read noise alone can explain (z<2): %d ; with dF>0: %d' % (amb, sum(m[0] > 0 for m in moves)))
