"""complex144 with both strands: bidirected pipeline (compressed, solved by CP-SAT) vs the uncompressed
doubled digraph solved by the HiGHS MILP of mimo_solve, for several objectives.  Different solver and different
formulation on the two sides, so agreement is not an artefact of one code path.  The uncompressed optimum
is also projected onto the compressed graph (must keep its value).
The compressed graph is solved a second time by the HiGHS MILP with hidden-read capacity rows (milp_*
columns).  Those rows assume the compression is sound, so that run is a speed reference, not the check.

    python check_c144_bi.py <graph_full_oriented.graphml | graph_with_rc.graphml> [out.json] [time limit s]

Objective: edge score = weight - theta, read reward = lam, free terminals (plus one fixed-terminal row).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import networkx as nx
from bidirected import NEG
from mimo_compress import compress
from mimo_solve import solve_milp
from bi_pipeline import biproblem_from_graphml, run_bi
from bi_solve import project
from mimo_solve import restore

path = sys.argv[1]; TL = float(sys.argv[3]) if len(sys.argv) > 3 else 900
G = nx.read_graphml(path); ws = sorted(float(d['weight']) for *_, d in G.edges(data=True))
med = float(np.median(ws)); q25 = float(np.quantile(ws, 0.25))
P0 = 'm64062_190803_042216/36898953/ccs-'; Q0 = 'm64062_190806_063919/1181955/ccs-'    # ends of the reference path
cases = [dict(theta=0, lam=0), dict(theta=0, lam=5000), dict(theta=0, lam=1e7),
         dict(theta=q25, lam=0), dict(theta=med, lam=0), dict(theta=ws[-1] * 0.9, lam=0),
         dict(theta=0, lam=0, start=P0, end=Q0)]
rows = []
for cs in cases:
    BP = biproblem_from_graphml(path, cs['theta'], cs['lam'], cs.get('start'), cs.get('end'))
    r = run_bi(BP, 'cpsat', TL); K = r['compressed']; D = r['expanded']
    t0 = time.time()
    U = compress(BP.oriented(), hidden=set())                       # nothing hidden: the doubled digraph itself
    dval, dsol, dst = solve_milp(U, TL); t1 = time.time()
    t2 = time.time(); mval, msol, mst = solve_milp(D, TL); t3 = time.time()      # HiGHS with capacity rows, compressed graph
    pval = None
    if dsol:
        _, pval = project(K, restore(U, dsol), D)
        pval = None if pval == NEG else pval
    rows.append(dict(case=cs, value=None if r['value'] == NEG else r['value'], reads=len(r['path'] or []),
                     consistent=r.get('consistent'), proven=r['status']['optimal'], bound=r['status']['bound'],
                     direct_value=None if dval == NEG else dval, direct_reads=(len(dsol['edges']) + 1) if dsol else 0,
                     direct_proven=dst['optimal'], direct_bound=dst['bound'],
                     same=(r['value'] != NEG and dval != NEG and abs(r['value'] - dval) <= 1e-6 * max(1, abs(dval))),
                     direct_optimum_projected=pval,
                     milp_value=None if mval == NEG else mval, milp_proven=mst['optimal'], sec_milp=round(t3 - t2, 2),
                     nodes=K.stats['nodes'], read_nodes=K.stats['read_nodes'], terminal_nodes=K.stats['terminal_nodes'],
                     edges=K.stats['edges'], pair_terms=K.stats['pair_corrections'], forbidden=K.stats['forbidden_pairs'],
                     hidden=K.stats['hidden'], blocks=K.stats['hidden_blocks'],
                     solver_nodes=len(D.nodes), solver_arcs=len(D.edges),
                     sec_compress=round(r['seconds']['compress'], 2), sec_solve=round(r['seconds']['solve'], 2),
                     sec_direct=round(t1 - t0, 2)))
    print(json.dumps(rows[-1]), flush=True)
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(dict(graph=Path(path).name, weight_min=ws[0], weight_q25=q25, weight_median=med,
                                                 weight_max=ws[-1], rows=rows), indent=1))
