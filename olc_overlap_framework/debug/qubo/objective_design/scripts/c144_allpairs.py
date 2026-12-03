"""All-pairs layout evidence on complex144 (read-only experiment).
A layout = path of oriented reads. Every graph arc (u->v) whose two oriented reads are in the layout in that order and whose
implied offset matches the alignment (within tol) counts as an 'implied overlap'. Compare candidate layouts."""
import sys, json, gzip, re, math
import networkx as nx, numpy as np
C = sys.argv[1]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v for i, v in enumerate(R)}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = {v: d['length'] for v, d in G.nodes(data=True)}
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def st(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']:
            c = [x for x in f if x.startswith('cg:Z:')][0][5:]
            return dict(X=sum(int(n) for n, op in cg.findall(c) if op == 'X'), LE=sum(1 for n, op in cg.findall(c) if op in 'ID' and int(n) >= 2))
for u, v, d in G.edges(data=True): d.update(st(d, u, v))
def lab(v): return '%d%s' % (pos[v[:-1]], '' if v[-1] == rori[v[:-1]] else "'")
node = lambda p, rev=False: flip(byp[p]) if rev else byp[p]
def seg(a, b, rev=False):
    return [node(p, True) for p in range(b, a - 1, -1)] if rev else [node(p) for p in range(a, b + 1)]
EPS, DEL = 2.2e-4, 6e-4     # substitution rate between same-copy reads, extra rate between copies (complex144 pooled values)
A_, B_ = math.log((1 - EPS) / (1 - EPS - DEL)), math.log((EPS + DEL) / EPS)
def evaluate(P, tol=400, detail=False):
    idx = {v: i for i, v in enumerate(P)}
    start = [0]
    for u, v in zip(P, P[1:]):
        if not G.has_edge(u, v): return None
        start.append(start[-1] + L[u] - G[u][v]['overlap_span'])
    out = dict(adj=[0, 0, 0, 0], far=[0, 0, 0, 0]); rows = []
    for u, v, d in G.edges(data=True):
        if u in idx and v in idx and idx[u] < idx[v]:
            off = start[idx[v]] - start[idx[u]]; exp = L[u] - d['overlap_span']
            if abs(off - exp) <= tol:
                k = 'adj' if idx[v] == idx[u] + 1 else 'far'
                o = out[k]; o[0] += 1; o[1] += d['overlap_span']; o[2] += d['X']; o[3] += d['LE']
                if detail and k == 'far': rows.append((lab(u), lab(v), d['overlap_span'], d['X'], d['LE']))
    tot = [out['adj'][i] + out['far'][i] for i in range(4)]
    out['llr'] = A_ * tot[1] - B_ * (tot[2] + tot[3]); out['tot'] = tot; out['span'] = start[-1] + L[P[-1]]; out['rows'] = rows
    return out
cands = {
 'reference': seg(0, 143),
 'flip A (0-48)': seg(0, 48, True) + seg(49, 143),
 'flip B (18-27)': seg(0, 17) + seg(18, 27, True) + seg(28, 143),
 'flip C (22-24)': seg(0, 21) + seg(22, 24, True) + seg(25, 143),
 'model-5 (A+B+C)': seg(28, 48, True) + seg(18, 21) + seg(22, 24, True) + seg(25, 27) + seg(0, 17, True) + seg(49, 143),
 "model-3 (0-49 flipped, 22-24 kept)": seg(25, 49, True) + seg(22, 24) + seg(0, 21, True) + seg(50, 143),
 'flip A2 (0-49)': seg(0, 49, True) + seg(50, 143),
}
if len(sys.argv) > 2 and sys.argv[2] == 'cands':
    ref = evaluate(cands['reference'])
    print('LLR weights: +%.5f per aligned base, -%.3f per substitution or long indel' % (A_, B_))
    for n, P in cands.items():
        e = evaluate(P, detail=True)
        if e is None: print(n, 'not a path'); continue
        print('%-36s adjacent: n=%d bp=%d subs=%d long=%d | non-adjacent implied: n=%d bp=%d subs=%d long=%d | all: subs+long per 10kb = %.2f | LLR-ref = %+.1f | span %d' % (
            n, *e['adj'], *e['far'], (e['tot'][2] + e['tot'][3]) / e['tot'][1] * 1e4, e['llr'] - ref['llr'], e['span']))
    # which non-adjacent implied pairs differ between reference and flips
    for n in ('flip A (0-48)', 'flip B (18-27)', 'flip C (22-24)'):
        r0 = set(evaluate(cands['reference'], detail=True)['rows']); r1 = evaluate(cands[n], detail=True)['rows']
        norm = lambda r: tuple(sorted((r[0].rstrip("'"), r[1].rstrip("'"))))
        k0 = {norm(r): r for r in r0}; k1 = {norm(r): r for r in r1}
        print('\n%s: non-adjacent implied pairs only in reference:' % n, sorted((k0[k] for k in k0 if k not in k1), key=lambda r: int(r[0].rstrip("'"))))
        print('%s: non-adjacent implied pairs only in flip:' % n, sorted((k1[k] for k in k1 if k not in k0), key=lambda r: int(r[0].rstrip("'"))))
