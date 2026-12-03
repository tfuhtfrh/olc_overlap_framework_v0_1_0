"""Site-level view at a junction (read-only): for one read, list every substitution / long-indel site seen in its alignments
(graph edges only), with which partners cover the site and which of them differ there."""
import sys, json, gzip, re
import networkx as nx
C = sys.argv[1]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v[:-1] for i, v in enumerate(R)}
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def paf(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']: return f
def diffs(f, me):
    """coverage interval and difference sites in coordinates of read `me` (forward strand of me)."""
    q, ql, qs, qe, sd, t, tl, ts, te = f[0], int(f[1]), int(f[2]), int(f[3]), f[4], f[5], int(f[6]), int(f[7]), int(f[8])
    c = [x for x in f if x.startswith('cg:Z:')][0][5:]
    tp, qo = ts, 0; out = []
    for n, op in cg.findall(c):
        n = int(n)
        qp = (qs + qo) if sd == '+' else (qe - 1 - qo)
        if op == 'X':
            for i in range(n): out.append(((tp + i) if me == t else ((qp + i) if sd == '+' else (qp - i)), 'X'))
        elif op in 'ID' and n >= 2: out.append((tp if me == t else qp, '%s%d' % (op, n)))
        if op in '=X': tp += n; qo += n
        elif op == 'I': qo += n
        else: tp += n
    return ((ts, te) if me == t else (qs, qe)), out
def table(p):
    me = byp[p]; rows = {}; cov = {}
    seen = set()
    for u, v, d in G.edges(data=True):
        if me not in (u[:-1], v[:-1]): continue
        if d['paf_line'] in seen: continue
        seen.add(d['paf_line'])
        other = v if u[:-1] == me else u
        same = (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]])
        name = '%d%s' % (pos[other[:-1]], '' if same else "'")
        iv, ds = diffs(paf(d, u, v), me); cov[name] = iv
        for x, k in ds: rows.setdefault(x, {})[name] = k
    print('\nread %d (%d bp), partners and covered intervals:' % (p, G.nodes[me + '+']['length']), ', '.join('%s:%d-%d' % (n, a, b) for n, (a, b) in sorted(cov.items(), key=lambda t: t[1])))
    summ = {}
    for x in sorted(rows):
        covering = sorted(n for n, (a, b) in cov.items() if a <= x < b)
        differing = sorted(rows[x])
        agree = [n for n in covering if n not in differing]
        cls = ('own-error' if not agree and len(covering) >= 2 else
               'single-cover' if len(covering) == 1 else
               'copy-difference' if all(n.endswith("'") for n in differing) and all(not n.endswith("'") for n in agree) else
               'anti' if all(not n.endswith("'") for n in differing) and all(n.endswith("'") for n in agree) else 'partner-error/mixed')
        summ[cls] = summ.get(cls, 0) + 1
        print('  pos %6d  differ: %-22s agree: %-22s -> %s' % (x, ','.join('%s(%s)' % (n, rows[x][n]) for n in differing), ','.join(agree), cls))
    print('  summary:', summ)
for p in map(int, sys.argv[2:]): table(p)
