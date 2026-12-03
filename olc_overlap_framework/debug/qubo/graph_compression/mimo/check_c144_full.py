"""complex144 graph_full_oriented (both strands, coupled): two-strand pipeline vs the same MILP on the
uncompressed graph, for several objectives.

    python check_c144_full.py <graph_full_oriented.graphml> [out.json] [time limit per solve, default 1800]
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import networkx as nx
from mimo_compress import compress
from mimo_solve import solve_milp
from pipeline import problem_from_graphml, run

path = sys.argv[1]; TL = float(sys.argv[3]) if len(sys.argv) > 3 else 1800
G = nx.read_graphml(path); ws = sorted(float(d['weight']) for *_, d in G.edges(data=True))
med = float(np.median(ws)); q25 = float(np.quantile(ws, 0.25))
P0 = 'm64062_190803_042216/36898953/ccs-'; Q0 = 'm64062_190806_063919/1181955/ccs-'
cases = [dict(theta=0, lam=0), dict(theta=0, lam=5000), dict(theta=0, lam=1e7),
         dict(theta=q25, lam=0), dict(theta=med, lam=0), dict(theta=ws[-1] * 0.9, lam=0),
         dict(theta=0, lam=0, start=P0, end=Q0)]
rows = []
for cs in cases:
    P = problem_from_graphml(path, cs['theta'], cs['lam'], cs.get('start'), cs.get('end'))
    t0 = time.time()
    D = compress(P, hidden=set())                                  # nothing hidden: the original graph
    dval, dsol, dst = solve_milp(D, TL); t1 = time.time()
    r = run(P, 'milp', TL); K = r['compressed']
    rows.append(dict(case=cs, value=r['value'], reads=len(r['path']), consistent=r['consistent'], proven=r['status']['optimal'],
                     bound=r['status']['bound'], direct_value=dval, direct_reads=len(dsol['edges']) + 1,
                     direct_proven=dst['optimal'], same=abs(r['value'] - dval) <= 1e-6 * max(1, abs(dval)),
                     nodes=K.stats['nodes'], real_nodes=K.stats['visible'], edges=K.stats['edges'],
                     pair_terms=K.stats['pair_corrections'], forbidden=K.stats['forbidden_pairs'],
                     cross_pairs=K.stats['pairs_between_mirror_components'], hidden=K.stats['hidden'],
                     two_face_reads=K.stats['reads_with_both_faces'],
                     sec_compress=round(r['seconds']['compress'], 2), sec_solve=round(r['seconds']['solve'], 2),
                     sec_direct=round(t1 - t0, 2)))
    print(json.dumps(rows[-1]), flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(dict(weight_min=ws[0], weight_q25=q25, weight_median=med,
                                                     weight_max=ws[-1], rows=rows), indent=1))
