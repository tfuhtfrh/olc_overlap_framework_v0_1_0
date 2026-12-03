"""Variant: quality counts substitutions plus indel events longer than 1 bp (1-bp indels ignored). beta = median per-base weight."""
import sys, json, gzip, re
sys.path.insert(0, sys.argv[1])
import numpy as np, networkx as nx
from bidirected import BiProblem
from bi_pipeline import run_bi
C = sys.argv[2]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}
L = {v[:-1]: float(d['length']) for v, d in G.nodes(data=True)}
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
for k in map(float, sys.argv[3:]):
    raw = {(u, v): d['matching_bases'] - k * (d['X'] + d['LE']) for u, v, d in G.edges(data=True)}
    b = float(np.median([raw[(u, v)] / d['overlap_span'] for u, v, d in G.edges(data=True)]))
    w = {(u, v): raw[(u, v)] - b * d['overlap_span'] for u, v, d in G.edges(data=True)}
    BP = BiProblem.from_digraph(G, w, {r: b * L[r] for r in L})
    r = run_bi(BP, 'cpsat', 240); P = r['path']; refv, _ = BP.value(R)
    cross = sum((u[-1] == rori[u[:-1]]) != (v[-1] == rori[v[:-1]]) for u, v in zip(P, P[1:]))
    adj = sum(1 for u, v in zip(P, P[1:]) if (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]]) and (pos[v[:-1]] - pos[u[:-1]]) * (1 if u[-1] == rori[u[:-1]] else -1) == 1)
    print(json.dumps(dict(k=k, beta=round(b, 4), optimum=round(r['value'], 1), proven=r['status'].get('optimal'), gap_vs_ref=round(r['value'] - refv, 1), reads=len(P), ref_adjacent=adj, cross=cross, check=r.get('check'))))
    segs = []; cur = [P[0]]
    for u, v in zip(P, P[1:]):
        same = (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]]) and abs(pos[v[:-1]] - pos[u[:-1]]) == 1
        if same: cur.append(v)
        else: segs.append(cur); cur = [v]
    segs.append(cur); print('   segments:', ' | '.join('%s..%s' % (lab(s[0]), lab(s[-1])) if len(s) > 1 else lab(s[0]) for s in segs), flush=True)
