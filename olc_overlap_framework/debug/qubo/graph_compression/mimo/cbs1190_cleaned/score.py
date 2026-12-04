"""Scores of the objective that does not have to visit every read, for one overlap graph.

    python score.py <objective_design/scripts dir> <graph.json> <aln.pkl> <reads-to-reference PAF | none> <scored.json> [nproc]

The objective, its parameters and the code that computes them are those of the objective-design notes (branch
claude/project-thread-s79cqs, objective_design/, README section 1); nothing is re-derived here.  graph.json and aln.pkl
come from that folder's export_graph.py and align_edges.py.

    F(layout) = sum over used reads of beta * length  +  sum over adjacent (u, v) of S_uv
    S_uv = W_uv - beta * o_uv,   W_uv = a * M_uv - sum of site penalties b(s)

Both variants are written: "unvoted" (every difference site counted as n = 2, m = 1) and "voted" (site penalties from
the reads that cover the site).  2*eps from the two-component Poisson mixture, delta = 3 * 2*eps,
beta = 0.95 * median(W / o).  The reference is used only to mark arcs as consistent or not; it does not enter a score.

scored.json: params, nodes {oriented read: length}, arcs [u, v, o, S_unvoted, S_voted, consistent with the reference],
truth {read: [contig, start, end, direction, mapq]} for reads with >= 80 % of their length aligned.
Arcs of the graph that have no base-level alignment at the expected ends are left out (as in the objective-design code).
"""
import sys, json, math
import numpy as np
LIB, GJ, ALN, TPAF, OUT = sys.argv[1:6]; NPROC = int(sys.argv[6]) if len(sys.argv) > 6 else 4
sys.path.insert(0, LIB)
import common, objlib                                           # noqa: E402
GAMMA = 0.05

if __name__ == '__main__':
    d = common.load(GJ, ALN, TPAF, rely=0.8, nproc=NPROC)
    keys = d.keys; R = d.records
    D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
    e2, dmix, share = objlib.estimate(D, M); e2 = max(e2, 1.0 / M.sum()); delta = 3 * e2; eps = e2 / 2
    a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2)
    b_unif = lambda n, m: min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap)
    b_none = lambda n, m: min(math.log(1 + delta / (2 * eps)), cap)
    S = {}; beta = {}
    for name, bfun in (('unvoted', b_none), ('voted', b_unif)):
        Wk = {k: a_ * R[k]['M'] - sum(bfun(n, m) for n, m in R[k]['nm']) for k in keys}
        beta[name] = float(np.median([Wk[k] / R[k]['o'] for k in keys])) * (1 - GAMMA)
        S[name] = {k: Wk[k] - beta[name] * R[k]['o'] for k in keys}
    medL = float(np.median(list(d.L.values())))
    rate = D / M
    params = dict(e2=e2, delta=delta, a=a_, cap=cap, b1=b_none(2, 1), k=b_none(2, 1) / a_, beta=beta, gamma=GAMMA,
                  median_read_length=medL, beta_times_median_read={n: beta[n] * medL for n in beta},
                  reads=len(d.L), arcs_in_graph=d.n_graph_arcs, arcs_scored=len(d.arcs), edges_aligned=len(keys),
                  difference_rate_quartiles=[float(x) for x in np.quantile(rate, [.25, .5, .75])],
                  difference_rate_pooled=float(D.sum() / M.sum()),
                  S_quantiles={n: [float(x) for x in np.quantile(list(S[n].values()), [.05, .5, .95])] for n in S},
                  share_of_arcs_with_negative_S={n: float(np.mean([S[n][k] < 0 for k in keys])) for n in S},
                  reads_with_reference_position=len(d.truth),
                  arcs_consistent_with_reference=sum(1 for v in d.arc_true.values() if v))
    arcs = [[u, v, R[k]['o'], S['unvoted'][k], S['voted'][k], bool(d.arc_true[(u, v)])] for (u, v), k in sorted(d.arcs.items())]
    truth = {r: [b[5], b[2], b[3], b[4], b[6]] for r, b in d.truth.items()}
    json.dump(dict(params=params, nodes=d.nodes, arcs=arcs, truth=truth), open(OUT, 'w'))
    print(json.dumps(params), flush=True)
