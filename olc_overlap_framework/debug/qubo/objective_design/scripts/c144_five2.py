import sys, json, gzip, re
import networkx as nx, numpy as np
C = sys.argv[1]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
T = {x['id']: x for x in json.load(open(C + '/truth.json'))}
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v for i, v in enumerate(R)}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def st(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']:
            c = [x for x in f if x.startswith('cg:Z:')][0][5:]
            s = dict(X=0, ID1=0, IDlong_ev=0, IDlong_bp=0, IDbp=0)
            for n, op in cg.findall(c):
                n = int(n)
                if op == 'X': s['X'] += n
                elif op in 'ID':
                    s['IDbp'] += n
                    if n == 1: s['ID1'] += 1
                    else: s['IDlong_ev'] += 1; s['IDlong_bp'] += n
            return s
for u, v, d in G.edges(data=True): d.update(st(d, u, v))
print('per-read truth (reads vs reference):')
for p in list(range(15, 30)) + [0, 1, 47, 48, 49]:
    x = T[byp[p][:-1]]; print('  read %3d  nm=%3d  identity=%.5f  mapq=%d  len=%d' % (p, x['nm'], x['approx_identity'], x['mapq'], x['qaln']))
nm = np.array([T[v[:-1]]['nm'] / T[v[:-1]]['block'] * 1e4 for v in R]); print('  all 144 reads: errors per 10kb vs reference: median %.1f p90 %.1f max %.1f' % (np.median(nm), np.percentile(nm, 90), nm.max()))
# pooled rates by class, restricted to reads 0..51
seen = set(); rows = []
for u, v, d in G.edges(data=True):
    key = min((u, v), (flip(v), flip(u)))
    if key in seen: continue
    seen.add(key); a, b = pos[u[:-1]], pos[v[:-1]]; su, sv = u[-1] == rori[u[:-1]], v[-1] == rori[v[:-1]]
    cls = 'cross' if su != sv else ('adjacent' if abs(a - b) == 1 else 'other-same')
    rows.append((cls, a, b, d['block'], d['X'], d['ID1'], d['IDlong_ev'], d['IDlong_bp'], d['IDbp']))
def pooled(sel, name):
    r = [x for x in rows if sel(x)]
    B = sum(x[3] for x in r)
    print('  %-44s n=%3d  aligned=%8d bp | per 10 kb: subs %.2f, 1-bp indels %.2f, longer indel events %.2f (%.2f bp) | zero-substitution edges %d' % (
        name, len(r), B, sum(x[4] for x in r) / B * 1e4, sum(x[5] for x in r) / B * 1e4, sum(x[6] for x in r) / B * 1e4, sum(x[7] for x in r) / B * 1e4, sum(x[4] == 0 for x in r)))
print('pooled alignment differences:')
pooled(lambda x: x[0] == 'adjacent' and max(x[1], x[2]) <= 51, 'reference-adjacent, reads 0-51')
pooled(lambda x: x[0] == 'adjacent' and min(x[1], x[2]) >= 52, 'reference-adjacent, reads 52-143')
pooled(lambda x: x[0] == 'cross' and max(x[1], x[2]) <= 51, 'cross-copy, both reads in 0-51')
pooled(lambda x: x[0] == 'cross' and max(x[1], x[2]) <= 51 and (min(x[1], x[2]) <= 17 or max(x[1], x[2]) >= 28), '  of which outer arms (a read in 0-17 or 28-51)')
pooled(lambda x: x[0] == 'cross' and 18 <= min(x[1], x[2]) and max(x[1], x[2]) <= 27, '  of which centre (both reads in 18-27)')
pooled(lambda x: x[0] == 'cross' and max(x[1], x[2]) > 51, 'cross-copy, other')
c = [x for x in rows if x[0] == 'cross' and max(x[1], x[2]) <= 51]
print('  cross edges in 0-51 pairing (a,b): sum of positions a+b: min %d median %d max %d' % (min(x[1] + x[2] for x in c), np.median([x[1] + x[2] for x in c]), max(x[1] + x[2] for x in c)))
