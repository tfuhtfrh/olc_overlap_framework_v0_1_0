"""Exactness on pieces of CBS1190 that a direct solve can prove.
Pieces: (a) small weak components of the whole graph together with their mirror image,
        (b) windows of the main component: the reads within a breadth-first ball around a random read.
For every piece and objective: bidirected pipeline (compress, CP-SAT on the compressed graph, restore, verify on the
piece) against the uncompressed doubled digraph solved by the HiGHS MILP (CP-SAT if HiGHS has not proven its
answer after 60 s; the row records which).
The direct optimum is also projected onto the compressed graph (must keep its value).

    python pieces.py <all.graphml> <main.graphml> <out.jsonl> <windows per size> <seed> <time limit> <sizes...>
"""
import json, random, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
from bidirected import NEG, BiProblem, flip
from mimo_compress import compress
from mimo_solve import solve_milp, restore
from bi_pipeline import run_bi
from bi_solve import project, solve_cpsat

allp, mainp, outp, nwin, seed, TL = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
sizes = [int(x) for x in sys.argv[7:]]
OBJ = dict(A=('zero', 1.0), B=('weight_b', 0.0))


def problem(G, reads, obj):
    attr, lam = OBJ[obj]; V = [r + s for r in reads for s in '+-']; H = G.subgraph(V)
    return BiProblem.from_digraph(H, {(u, v): float(d[attr]) for u, v, d in H.edges(data=True)}, {r: lam for r in reads})


def check(kind, name, G, reads, out):
    for obj in OBJ:
        BP = problem(G, reads, obj); t0 = time.time()
        r = run_bi(BP, 'cpsat', TL); K = r['compressed']; D = r['expanded']; t1 = time.time()
        U = compress(BP.oriented(), hidden=set()); dval, dsol, dst = solve_milp(U, min(TL, 60)); dsolver = 'highs'
        if not dst['optimal']:                               # HiGHS did not finish: CP-SAT on the same uncompressed graph
            dval, dsol, dst = solve_cpsat(U, TL); dsolver = 'cpsat'
        t2 = time.time()
        pval = None
        if dsol: _, pval = project(K, restore(U, dsol), D)
        both = bool(r['status']['optimal'] and dst['optimal'])
        same = (r['value'] != NEG and dval != NEG and abs(r['value'] - dval) <= 1e-6 * max(1, abs(dval))) or (r['value'] == NEG and dval == NEG)
        row = dict(kind=kind, name=name, obj=obj, reads=len(BP.reads), edges=BP.n_edges, hidden=K.stats['hidden'],
                   read_nodes=K.stats['read_nodes'], terminals=K.stats['terminal_nodes'], cedges=K.stats['edges'],
                   pair_terms=K.stats['pair_corrections'] + K.stats['forbidden_pairs'],
                   value=None if r['value'] == NEG else r['value'], direct=None if dval == NEG else dval,
                   proven=r['status']['optimal'], direct_proven=dst['optimal'], direct_solver=dsolver, both_proven=both, same=bool(same),
                   consistent=r.get('consistent'), projected=None if pval in (None, NEG) else pval,
                   projected_same=(pval is not None and pval != NEG and abs(pval - dval) <= 1e-6 * max(1, abs(dval))),
                   path_reads=len(r['path'] or []), sec_pipeline=round(t1 - t0, 2), sec_direct=round(t2 - t1, 2))
        out.write(json.dumps(row) + '\n'); out.flush()
        flag = '' if (not both or (same and row['consistent'] and row['projected_same'])) else '   <-- MISMATCH'
        print(kind, name, obj, 'reads', row['reads'], 'hidden', row['hidden'], 'value', row['value'], 'direct', row['direct'],
              'proven', row['proven'], row['direct_proven'], 'sec', row['sec_pipeline'], row['sec_direct'], flag, flush=True)


out = open(outp, 'a'); rng = random.Random(seed)
if 0 in sizes:                                             # (a) small components, each with its mirror image
    GA = nx.read_graphml(allp); seen = set(); k = 0
    for C in sorted(nx.weakly_connected_components(GA), key=lambda c: (-len(c), min(c))):
        if len(C) < 3 or len(C) > 1000 or min(C) in seen: continue
        S = set(C) | {flip(v) for v in C}; seen |= S
        check('component', 'c%d_%d' % (k, len(C)), GA, sorted({v[:-1] for v in S}), out); k += 1
GM = nx.read_graphml(mainp); R = sorted({v[:-1] for v in GM})
nb = {r: set() for r in R}
for u, v in GM.edges(): nb[u[:-1]].add(v[:-1]); nb[v[:-1]].add(u[:-1])
for n in sizes:                                            # (b) windows of the main component
    if n == 0: continue
    for i in range(nwin):
        s = rng.choice(R); ball = [s]; got = {s}; q = 0
        while q < len(ball) and len(ball) < n:
            for y in sorted(nb[ball[q]]):
                if y not in got and len(ball) < n: got.add(y); ball.append(y)
            q += 1
        check('window', 'w%d_%d_%s' % (n, i, s.split('/')[1]), GM, sorted(ball), out)
