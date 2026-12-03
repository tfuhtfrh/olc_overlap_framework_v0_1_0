"""Exactness on pieces that a direct MILP can still prove: compressed pipeline vs the same MILP on the uncompressed piece.
    python check_pieces.py <pipeline dir> <graphml> <out.json> components <min size> <max size> <TL>
    python check_pieces.py <pipeline dir> <graphml> <out.json> windows <reads per window> <count> <seed> <TL> [labels.json | -] [piece index] [objectives]
      labels.json: seed only at both-face reads; piece index / objectives: rerun one piece (e.g. with a longer time limit)
Objectives: A = number of reads (c = 1, w = 0), B = sum of weight_b; free endpoints."""
import sys, time, json, random
sys.path.insert(0, sys.argv[1])
import networkx as nx
from mimo_compress import Problem, compress, NEG
from mimo_solve import solve_milp
from pipeline import run
G0 = nx.read_graphml(sys.argv[2]); mode = sys.argv[4]
phys = lambda v: v[:-1]
pieces = []
if mode == 'components':
    lo, hi, TL = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    for C in sorted(nx.weakly_connected_components(G0), key=lambda C: (-len(C), min(C))):
        if lo <= len(C) <= hi: pieces.append(('component', sorted(C)))
else:
    n, cnt, seed, TL = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8])
    rng = random.Random(seed); U = G0.to_undirected(as_view=True); reads = sorted({phys(v) for v in G0})
    if len(sys.argv) > 9 and sys.argv[9] != '-': reads = sorted(json.load(open(sys.argv[9]))['both'])      # seeds: reads that keep both faces
    face = {}
    for v in G0: face.setdefault(phys(v), []).append(v)
    for _ in range(cnt):
        r0 = rng.choice(reads); got = [r0]; seen = {r0}; i = 0
        while i < len(got) and len(got) < n:                 # breadth-first over reads
            for v in face[got[i]]:
                for x in sorted(U[v]):
                    if phys(x) not in seen and len(got) < n: seen.add(phys(x)); got.append(phys(x))
            i += 1
        pieces.append(('window', sorted(v for r in got for v in face[r])))
rows = []
ONLY = int(sys.argv[10]) if len(sys.argv) > 10 else None; OBJ = sys.argv[11] if len(sys.argv) > 11 else 'AB'   # rerun one piece
for ip, (kind, nodes) in enumerate(pieces):
    if ONLY is not None and ip != ONLY: continue
    H = G0.subgraph(nodes).copy()
    for obj in OBJ:
        w = {(u, v): (0.0 if obj == 'A' else float(d['weight_b'])) for u, v, d in H.edges(data=True)}
        P = Problem(H, w, {v: (1.0 if obj == 'A' else 0.0) for v in H}, {v: phys(v) for v in H})
        t0 = time.time(); D = compress(P, hidden=set()); dval, dsol, dst = solve_milp(D, TL); t1 = time.time()
        r = run(P, 'milp', TL); K = r['compressed']; st = K.stats
        same = (r['value'] == dval) or abs(r['value'] - dval) <= 1e-6 * max(1.0, abs(dval))
        rows.append(dict(kind=kind, objective=obj, vertices=len(H), edges=H.number_of_edges(), value=r['value'], direct_value=dval,
                         same=same, proven=r['status']['optimal'], direct_proven=dst['optimal'], consistent=r.get('consistent'),
                         mode=st.get('mode', 'one_strand'), mirror_dropped=r['mirror_components_dropped'],
                         nodes=st['nodes'], visible=st['visible'], hidden=st['hidden'], c_edges=st['edges'], pair_terms=st['pair_corrections'],
                         two_face_reads=st.get('reads_with_both_faces'), sec_compress=round(r['seconds']['compress'], 2),
                         sec_solve=round(r['seconds']['solve'], 2), sec_direct=round(t1 - t0, 2)))
        print(json.dumps(rows[-1]), flush=True)
        json.dump(rows, open(sys.argv[3], 'w'), indent=1)
ok = [x for x in rows if x['proven'] and x['direct_proven']]
print('SUMMARY rows', len(rows), 'both proven', len(ok), 'same among proven', sum(x['same'] for x in ok),
      'mismatch among proven', sum(not x['same'] for x in ok), flush=True)
