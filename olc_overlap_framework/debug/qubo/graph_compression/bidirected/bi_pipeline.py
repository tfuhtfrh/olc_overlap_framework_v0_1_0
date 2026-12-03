"""Stand-alone pipeline on the bidirected graph:
oriented graph -> fold to bidirected -> compress -> exact solve -> restore -> verify on the original.

    python bi_pipeline.py graph_full_oriented.graphml outdir [--theta T] [--lam L] [--start V --end V]
                          [--solver auto|brute|cpsat|bimilp|milp] [--time-limit S]

Edge score = weight - theta, read reward = lam.  Nodes of the input are named read+ / read- and the
graph must be closed under reverse complement.  Writes compressed.json and result.json to outdir.

Solvers for the compressed instance (all exact; the answer is proven only if status.optimal is true):
  brute   exhaustive search (small instances)
  cpsat   OR-Tools CP-SAT on the doubled form (pip install ortools); uses nothing but the compressed graph
  milp    HiGHS MILP of mimo_solve (MTZ) on the doubled form, with the capacity rows added there on 12-03
          (every hidden read at most once, read off the restore tables); fastest on complex144, but the
          rows take the soundness of the compression for granted, so do not use it to test the compression
  bimilp  HiGHS MILP written on the bidirected graph itself, cycle cuts added between solves (loose bound)
auto = brute for at most 9 nodes, else cpsat if OR-Tools is installed, else milp.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bidirected import NEG, BiProblem, BiCompressed, compress_bi, tau_fixed      # noqa: E402
from mimo_solve import solve_bruteforce, solve_milp, restore                     # noqa: E402
from bi_solve import solve_milp_bi, solve_cpsat                                  # noqa: E402


def run_bi(BP, solver='auto', time_limit=600, roundtrip=True, **kw):
    """Compress, solve exactly, restore and verify on the original bidirected instance."""
    t0 = time.time()
    K = compress_bi(BP, **kw)
    t1 = time.time()
    if roundtrip: K = BiCompressed.from_json(json.loads(json.dumps(K.to_json())))    # exercise the file format
    D = K.expand()
    if solver == 'auto':
        if len(K.nodes) <= 9: solver = 'brute'
        else:
            try:
                import ortools  # noqa: F401
                solver = 'cpsat'
            except ImportError: solver = 'milp'
    if solver == 'brute':
        val, sol = solve_bruteforce(D); status = dict(optimal=True, status='exhaustive', bound=None)
    elif solver == 'cpsat': val, sol, status = solve_cpsat(D, time_limit)
    elif solver == 'bimilp': val, sol, status = solve_milp_bi(K, time_limit)
    else: val, sol, status = solve_milp(D, time_limit)
    status['solver'] = solver
    t2 = time.time()
    out = dict(value=val, path=None, compressed=K, expanded=D, status=status,
               seconds=dict(compress=t1 - t0, solve=t2 - t1))
    if sol is None: return out
    path = restore(D, sol)
    v0, why = BP.value(path)
    out.update(path=path, original_value=v0, check=why, solution=sol,
               consistent=(why == 'ok' and abs(v0 - val) <= 1e-6 * max(1.0, abs(val))))
    return out


def biproblem_from_graphml(path, theta=0.0, lam=0.0, start=None, end=None, weight='weight'):
    G = nx.read_graphml(path)
    w = {(u, v): float(d[weight]) - theta for u, v, d in G.edges(data=True)}
    reads = sorted({v[:-1] for v in G})
    tau = tau_fixed(reads, start, end) if start is not None else None
    return BiProblem.from_digraph(G, w, {r: lam for r in reads}, tau)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('graphml'); ap.add_argument('outdir')
    ap.add_argument('--theta', type=float, default=0.0); ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--start'); ap.add_argument('--end')
    ap.add_argument('--solver', default='auto'); ap.add_argument('--time-limit', type=float, default=600)
    a = ap.parse_args()
    if (a.start is None) != (a.end is None): ap.error('give both --start and --end, or neither')
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    BP = biproblem_from_graphml(a.graphml, a.theta, a.lam, a.start, a.end)
    r = run_bi(BP, a.solver, a.time_limit)
    K = r.pop('compressed'); D = r.pop('expanded')
    (out / 'compressed.json').write_text(json.dumps(K.to_json(), ensure_ascii=False))
    r['compression'] = K.stats
    r['expanded_for_solver'] = dict(nodes=len(D.nodes), arcs=len(D.edges), arc_pairs=len(D.pairs))
    r['value'] = None if r['value'] == NEG else r['value']
    r['reads_on_path'] = len(r['path']) if r.get('path') else 0
    (out / 'result.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ('path', 'solution')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
