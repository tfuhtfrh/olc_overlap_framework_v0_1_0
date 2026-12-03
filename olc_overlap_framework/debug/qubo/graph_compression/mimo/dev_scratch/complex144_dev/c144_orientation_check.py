"""complex144 full +/- graph: can the reads be given one orientation each so that the graph splits
into two mirror copies?  Signed-graph (Ising) view: edge A^sa -> B^sb is 'kept' iff sigma_A*sigma_B == sa*sb.
Reports conflicting read pairs, a short odd cycle, and the exact max-weight orientation (MILP).
Usage: python c144_orientation_check.py <graph_full_oriented.graphml> <graph.graphml>"""
import sys, json, itertools
import networkx as nx, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
full = nx.read_graphml(sys.argv[1]); one = nx.read_graphml(sys.argv[2])
rid = lambda n: n[:-1]; sg = lambda n: 1 if n[-1] == '+' else -1
reads = sorted({rid(n) for n in full}); idx = {r: i for i, r in enumerate(reads)}
ref = {rid(n): sg(n) for n in one}                       # reference-chosen orientation
pair = {}                                                 # unordered read pair -> [weight same-sign, weight opposite-sign], counts
for u, v, d in full.edges(data=True):
    a, b = rid(u), rid(v); key = tuple(sorted((a, b))); J = sg(u) * sg(v)
    p = pair.setdefault(key, {1: 0.0, -1: 0.0, 'n1': 0, 'n-1': 0})
    p[J] += float(d['weight']); p['n1' if J == 1 else 'n-1'] += 1
both = [k for k, p in pair.items() if p[1] > 0 and p[-1] > 0]
out = {'reads': len(reads), 'read_pairs_with_overlap': len(pair), 'pairs_with_both_same_and_opposite_overlap': len(both)}
if both:
    k = both[0]; out['example_pair'] = {'reads': k, 'edges': [(u, v, d['weight']) for u, v, d in full.edges(data=True) if tuple(sorted((rid(u), rid(v)))) == k]}
# balance test: propagate signs over a spanning forest, count violated pairs
S = nx.Graph(); S.add_nodes_from(reads)
for (a, b), p in pair.items():
    for J in (1, -1):
        if p[J] > 0: S.add_edge(a, b) if not S.has_edge(a, b) else None
out['read_graph_components'] = nx.number_connected_components(S)
# exact max-weight orientation: x_i in {0,1}; per pair d = x_a xor x_b
P = list(pair.items()); n = len(reads); m = len(P)
c = np.zeros(n + m); const = 0.0; rows = []; lo = []; hi = []
for j, ((a, b), p) in enumerate(P):
    # kept weight = p[1]*(1-d) + p[-1]*d   -> maximise  => minimise -(p[-1]-p[1])*d - p[1]
    c[n + j] = -(p[-1] - p[1]); const += p[1]
    ia, ib = idx[a], idx[b]
    for coef, l, h in (({ia: 1, ib: 1, n + j: -1}, 0, np.inf), ({ia: -1, ib: -1, n + j: -1}, -2, np.inf),
                       ({ia: 1, ib: -1, n + j: -1}, -np.inf, 0), ({ia: -1, ib: 1, n + j: -1}, -np.inf, 0)):
        r = np.zeros(n + m)
        for k2, v2 in coef.items(): r[k2] = v2
        rows.append(r); lo.append(l); hi.append(h)
res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(n + m), bounds=Bounds(0, 1))
x = np.round(res.x[:n]).astype(int); sigma = {r: (1 if x[idx[r]] else -1) for r in reads}
tot = sum(p[1] + p[-1] for p in pair.values())
kept = lambda s: sum(p[s[a] * s[b]] for (a, b), p in pair.items())
agree = sum(1 for r in reads if sigma[r] == ref[r]); agree = max(agree, n - agree)
out['milp_status'] = res.message
out['total_pair_weight'] = tot
out['kept_weight_share_reference_orientation'] = round(kept(ref) / tot, 4)
out['kept_weight_share_best_orientation'] = round(kept(sigma) / tot, 4)
out['best_orientation_reads_agreeing_with_reference'] = f'{agree}/{n}'
out['reads_differing'] = n - agree
# after applying the best orientation: does one copy equal the recommended graph?
copy1 = {r + ('+' if sigma[r] == 1 else '-') for r in reads}
if next(iter(one.nodes())) not in copy1: copy1 = {r + ('-' if sigma[r] == 1 else '+') for r in reads}
H = full.subgraph(copy1)
out['best_copy'] = {'vertices': H.number_of_nodes(), 'edges': H.number_of_edges(),
                    'same_nodes_as_graph_graphml': set(H.nodes()) == set(one.nodes()),
                    'same_edges_as_graph_graphml': set(H.edges()) == set(one.edges())}
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
# --- how the weight-optimal orientation relates to the reference path ---
if len(sys.argv) > 3:
    order = json.load(open(sys.argv[3]))['nodes']; posr = {rid(n): i for i, n in enumerate(order)}
    flip_all = agree != sum(1 for r in reads if sigma[r] == ref[r])
    s2 = {r: (-sigma[r] if flip_all else sigma[r]) for r in reads}
    flipped = sorted(posr[r] for r in reads if s2[r] != ref[r])
    runs = []
    for p in flipped:
        if runs and p == runs[-1][1] + 1: runs[-1][1] = p
        else: runs.append([p, p])
    cut = [(i, i + 1) for i in range(len(order) - 1) if s2[rid(order[i])] * s2[rid(order[i + 1])] != sg(order[i]) * sg(order[i + 1])]
    viol = [(u, v, d['weight']) for u, v, d in full.edges(data=True) if s2[rid(u)] * s2[rid(v)] != sg(u) * sg(v)]
    cross_ref = [(u, v) for u, v in full.edges() if ref[rid(u)] * ref[rid(v)] != sg(u) * sg(v)]
    ends = sorted({posr[rid(n)] for u, v in cross_ref for n in (u, v)})
    eruns = []
    for p in ends:
        if eruns and p <= eruns[-1][1] + 1: eruns[-1][1] = p
        else: eruns.append([p, p])
    print(json.dumps({'flipped_read_positions_runs': runs, 'reference_path_edges_cut_by_best_orientation': cut,
                      'edges_violated_by_best_orientation': len(viol), 'violated_weight': sum(w for *_, w in viol),
                      'violated_edges': [(posr[rid(u)], u[-1], posr[rid(v)], v[-1], w) for u, v, w in viol],
                      'reference_cross_edge_read_position_runs': eruns}, indent=1, default=str))
