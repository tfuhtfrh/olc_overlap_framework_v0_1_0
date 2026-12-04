"""Layout of a circular genome with the path objective and the compression of the project, and a check against a reference.

    python solve_circle.py <mimo dir> <scored.json> <unvoted|voted> <all-vs-all PAF of the reads | none>
                           <reads against the DOUBLED reference, PAF | none> <mito contig> <its length> <out prefix> [key=value ...]
    keys: tl=120 (seconds per MILP)  min_reads=5  anchors=all|<n> (how many anchor reads to try, longest first)
          margin=300 (bp around the cut point)  across_idn=0.88 (identity from which an overlap may say "lies across")
          direct=1 (also solve the uncompressed model)  linear=1 (also solve the unchanged problem)
          jobs=1 (anchors solved in parallel processes; the result does not depend on it)
          across_full=0 with across_idn=0.92: the first, too strict reading of "lies across" (aligned part only,
          threshold of the graph), kept to reproduce the test in which it let a few tours go round twice

The objective is unchanged (score.py):  value = sum over used reads of beta * length + sum over adjacent pairs of S.
What a circle needs, and how it is done here without touching the compression or the solver:

  linear   the problem as it is solved for the nuclear blocks: one simple path, free ends.  On a circle the path has
           no reason to stop after one turn, and nothing scores the join of its last read to its first.
  circle   a closed tour = a path that starts and ends at the same read, the ANCHOR.  The anchor vertex is split in
           two: a start copy that keeps its outgoing arcs and an end copy that keeps its incoming arcs; start and end
           of the path are fixed to them (the compression and the MILP already take fixed ends).  The value of the
           path is the value of the tour: every read once, every join once, the closing join included.
  one turn only   every turn of a tour has to pass the anchor's position on the genome.  A point of the anchor is
           chosen as the CUT POINT and the other reads that lie across it are taken out of the problem.  Then the
           anchor is the only read across that point, each read is used at most once, so the tour goes round exactly
           once.  The cut point is the point of the anchor (1 kb away from its ends) that the fewest reads lie
           across, among the points that leave a way round at all (a point near an end of the anchor takes out
           every read that overlaps that end; such points are skipped: candidates are tried in order, fewest
           reads first).  "Lies across" is read off the overlaps: the arcs of the graph (an arc anchor -> x with
           overlap o says x covers the last o bases of the anchor) and, if given, the all-vs-all PAF.  From the
           PAF every overlap of >= 1 kb with identity >= across_idn counts, and the other read is taken at its
           full length: laid on the anchor the way the overlap says, also where the alignment itself stops early.
           The threshold is deliberately lower than that of the graph (0.92): a read that is wrongly kept across
           the cut point opens a second way round and the objective takes it (more reads, more value), a read
           that is wrongly taken out costs nothing but its place in the layout.
           The price: the reads taken out are not placed.  The anchor itself covers that stretch.

Every read of the block is tried as anchor (or the <n> longest).  The tours of the different anchors should have about
the same length; the answer is the tour with the highest value among those within 20 % of the median length, and the
tours set aside are reported (a tour of twice the common length is a tour that found a way round twice).  Each problem is compressed twice (hide as much as possible /
hide only what pays) and solved as compressed and as uncompressed model with HiGHS, like the nuclear blocks.

Check against the reference (never used above): reads are placed on the doubled mitochondrial contig, positions are
taken modulo its length.  A join is consistent when both reads travel the same way and the step on the reference
equals the step in the layout within 1 kb + 5 %; the number of turns is the sum of the reference steps divided by the
contig length.

Writes <prefix>.json (with read names: private) and <prefix>.summary.json (numbers only).
"""
import sys, json, time, collections
sys.path.insert(0, sys.argv[1])
import networkx as nx                                            # noqa: E402
from mimo_compress import NEG, Problem, Compressed, compress     # noqa: E402
from mimo_solve import solve_milp, restore                       # noqa: E402
from mimo_strand import compress_strand                          # noqa: E402

SCORED, VAR, AVA, RPAF, MITO, GLEN, PREFIX = sys.argv[2:9]; GLEN = int(GLEN)
o = dict(tl='120', min_reads='5', anchors='all', margin='300', across_idn='0.88', direct='1', linear='1', jobs='1'); o.update(a.split('=', 1) for a in sys.argv[9:])
TL = float(o['tl']); MINR = int(o['min_reads']); MARGIN = int(o['margin']); ACROSS = float(o['across_idn']); JOBS = int(o['jobs'])
sc = json.load(open(SCORED)); beta = sc['params']['beta'][VAR]; col = 3 if VAR == 'unvoted' else 4
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = sc['nodes']
G = nx.DiGraph(); G.add_nodes_from(L); W = {}; OV = {}
for a in sc['arcs']:
    u, v = a[0], a[1]
    if u[:-1] == v[:-1]: continue
    G.add_edge(u, v); W[(u, v)] = a[col]; OV[(u, v)] = a[2]
BLOCKS = []; seen = set()
for C in sorted(nx.weakly_connected_components(G), key=lambda c: min(c)):
    reads = frozenset(x[:-1] for x in C)
    if reads in seen: continue
    seen.add(reads)
    if len(reads) >= MINR: BLOCKS.append((sorted(C), sorted(reads), len(reads) * 2 == len(C)))
BLOCKS.sort(key=lambda b: -len(b[1]))

# ---- where the other reads lie on each read (for the cut point) --------------------------------------------------
ON = collections.defaultdict(list)                # read -> [(from, to, other read)] in the read's forward coordinates
for (u, v), ov in OV.items():
    a, b = u[:-1], v[:-1]; la, lb = L[u], L[v]
    ON[a].append((la - ov, la, b) if u[-1] == '+' else (0, ov, b))            # v covers the end of oriented u
    ON[b].append((0, ov, a) if v[-1] == '+' else (lb - ov, lb, a))            # u covers the start of oriented v
if AVA != 'none':
    inb = {r for b in BLOCKS for r in b[1]}
    for line in open(AVA):
        c = line.split('\t', 12); q, t = c[0], c[5]
        if q == t or q not in inb or t not in inb: continue
        qs, qe, ts, te = int(c[2]), int(c[3]), int(c[7]), int(c[8])
        if min(qe - qs, te - ts) < 1000: continue
        dv = [x for x in c[12].split('\t') if x.startswith('dv:f:')]
        if (1.0 - float(dv[0][5:]) if dv else int(c[9]) / max(1, int(c[10]))) < ACROSS: continue
        ql, tl = int(c[1]), int(c[6])                 # the other read at its full length, laid on this read as the overlap says
        if o.get('across_full', '1') != '1': ON[q].append((qs, qe, t)); ON[t].append((ts, te, q))        # (aligned part only)
        elif c[4] == '+': ON[q].append((qs - ts, qe + (tl - te), t)); ON[t].append((ts - qs, te + (ql - qe), q))
        else:           ON[q].append((qs - (tl - te), qe + ts, t)); ON[t].append((ts - (ql - qe), te + qs, q))


def cut_points(r, reads):
    """[(point, reads across it)], best first: the points of r, >= 1 kb from its ends, ordered by how few other reads of
    the block lie across them (ties: nearer to the middle of r).  Points with the same set of reads are listed once."""
    n = int(L[r + '+']); cand = []
    for p in range(1000, max(1001, n - 1000) + 1, 250):
        K = frozenset(x for s, e, x in ON[r] if x in reads and s - MARGIN <= p <= e + MARGIN)
        cand.append(((len(K), abs(p - n / 2)), p, K))
    out = []; seen = set()
    for _, p, K in sorted(cand, key=lambda t: t[0]):
        if K not in seen: seen.add(K); out.append((p, K))
    return out


def model(K): return len(K.nodes) + len(K.edges) + len(K.pairs)


def solve_both(Q):
    """compression twice, HiGHS on the compressed model (hide what pays) and on the uncompressed one"""
    r = {}; Ks = {}
    for name, sa in (('max_hide', False), ('pays', True)):
        t = time.time(); K = compress_strand(Q, size_aware=sa)
        K = Compressed.from_json(json.loads(json.dumps(K.to_json()))); Ks[name] = K
        r[name] = dict(nodes=len(K.nodes), edges=len(K.edges), pairs=len(K.pairs), model=model(K), seconds=round(time.time() - t, 2))
    r['model_before'] = Q.G.number_of_nodes() + Q.G.number_of_edges()
    best = None
    for name, M in [('compressed', Ks['pays'])] + ([('direct', compress(Q, hidden=set()))] if o['direct'] == '1' else []):
        t = time.time(); val, sol, st = solve_milp(M, TL)
        row = dict(value=None if val == NEG else val, optimal=bool(st.get('optimal')), status=str(st.get('status')), seconds=round(time.time() - t, 2))
        if sol is not None:
            path = restore(M, sol); v0, why = Q.value(path)
            row.update(reads_used=len(path), check=why, revalued=v0, consistent=bool(why == 'ok' and abs(v0 - val) <= 1e-6 * max(1.0, abs(val))))
            if why == 'ok' and (best is None or v0 > best[0]): best = (v0, path, name)
        r[name] = row
    if 'direct' in r:
        a, b = r['compressed'], r['direct']
        r['both_proven'] = bool(a['optimal'] and b['optimal'])
        r['same_value'] = bool(a['value'] is not None and b['value'] is not None and abs(a['value'] - b['value']) <= 1e-6 * max(1.0, abs(b['value'])))
    return r, best


def linear(C):
    H = G.subgraph(C)
    Q = Problem(H, {e: W[e] for e in H.edges()}, {v: beta * L[v] for v in C}, {v: v[:-1] for v in C})
    return solve_both(Q)


END = '#end'


def circle(C, reads, anchor):
    """best closed tour through anchor+ that goes round once: (row, tour as list of oriented reads) or (row, None)"""
    a = anchor + '+'; tried = 0
    for p, K in cut_points(anchor, set(reads)):
        tried += 1
        keep = [v for v in C if v[:-1] not in K and v[:-1] != anchor]
        H = nx.DiGraph(); H.add_nodes_from(keep); H.add_node(a); H.add_node(a + END)
        w = {}
        for u, v in G.subgraph(keep + [a]).edges():
            if v == a: H.add_edge(u, a + END); w[(u, a + END)] = W[(u, v)]         # arcs into the anchor go to its end copy
            else: H.add_edge(u, v); w[(u, v)] = W[(u, v)]
        row = dict(anchor_length=int(L[a]), cut_point=p, cut_points_tried=tried, reads_across_cut_point=len(K), reads_left=len({v[:-1] for v in keep}) + 1)
        if nx.has_path(H, a, a + END): break
    else: row['feasible'] = False; return row, None
    R = set(nx.descendants(H, a)) & set(nx.ancestors(H, a + END)) | {a, a + END}          # only what lies on some anchor-to-anchor path
    H = H.subgraph(sorted(R)).copy(); w = {e: w[e] for e in H.edges()}
    c = {v: beta * L[v] for v in H if v != a + END}; c[a + END] = 0.0
    phys = {v: v[:-1] for v in H if v != a + END}; phys[a + END] = anchor + END
    Q = Problem(H, w, c, phys, start=a, end=a + END)
    r, best = solve_both(Q); row.update(r); row['feasible'] = best is not None
    if best is None: return row, None
    tour = best[1][:-1]; row.update(value=best[0], reads_in_tour=len(tour), source=best[2],
                                    length=int(round(sum(L[u] - OV[(u, v)] for u, v in zip(tour, tour[1:] + tour[:1])))))
    return row, tour


# ---- reference: positions on a circle ------------------------------------------------------------------------------
TRUTH = {}
if RPAF != 'none':
    hits = collections.defaultdict(list)
    for line in open(RPAF):
        c = line.split('\t', 12)
        hits[c[0]].append((int(c[3]) - int(c[2]), c[5], int(c[1]), int(c[2]), int(c[3]), int(c[7]), int(c[8]), c[4]))
    for r, hs in hits.items():
        ln, ctg, ql, qs, qe, ts, te, sd = max(hs)
        if ctg != MITO: continue
        st = ts - qs if sd == '+' else ts - (ql - qe); en = te + (ql - qe) if sd == '+' else te + qs
        TRUTH[r] = dict(start=st % GLEN, span=en - st, dir=1 if sd == '+' else -1, share=ln / ql,
                        pieces=sorted((a_[3], a_[4], a_[5] % GLEN, a_[6] - a_[5], a_[7]) for a_ in hs if a_[1] == MITO and a_[0] >= 300),
                        elsewhere=sum(a_[0] for a_ in hs if a_[1] != MITO))


def travel(v):
    """(direction, position of the read's first base along that direction, modulo the contig) for reads aligned over >= 80 %"""
    t = TRUTH.get(v[:-1])
    if t is None or t['share'] < 0.8: return None
    d = t['dir'] * (1 if v[-1] == '+' else -1)
    return d, (t['start'] if d == 1 else -(t['start'] + t['span'])) % GLEN


def union_mod(iv):
    cov = [0] * (GLEN // 100 + 1)
    for s, ln in iv:
        for k in range(int(s) // 100, int(s + ln) // 100 + 1): cov[k % len(cov)] = 1
    return sum(cov) * 100


def judge(seq, closed):
    """joins of a layout against the circular reference; seq = oriented reads in order"""
    pairs = list(zip(seq, seq[1:] + (seq[:1] if closed else [])))
    j = collections.Counter(); steps = []; devs = []
    placed = [i for i, v in enumerate(seq) if travel(v)]
    # every placed read against the previous placed one (reads without a position are bridged, as for the nuclear blocks)
    pos = [0.0]
    for u, v in zip(seq, seq[1:]): pos.append(pos[-1] + L[u] - OV[(u, v)])
    total = pos[-1] + (L[seq[-1]] - OV[(seq[-1], seq[0])] if closed else L[seq[-1]])
    idx = placed + ([placed[0]] if closed and len(placed) > 1 else [])
    for a_, b_ in zip(idx, idx[1:]):
        ta, tb = travel(seq[a_]), travel(seq[b_]); dlay = (pos[b_] - pos[a_]) if b_ > a_ else (total - pos[a_] + pos[b_])
        if ta[0] != tb[0]: j['direction flips'] += 1; continue
        ref = (tb[1] - ta[1]) % GLEN
        # the layout step may be longer than one turn of the reference only if the layout goes round more than once
        k = round((dlay - ref) / GLEN); dev = dlay - (ref + k * GLEN)
        steps.append(ref + k * GLEN); devs.append(int(round(dev)))
        j['consistent' if abs(dev) <= 1000 + 0.05 * dlay else 'offset'] += 1
    cov = union_mod([(t['start'], t['span']) for t in (TRUTH.get(v[:-1]) for v in seq) if t and t['share'] >= 0.8]
                    + [(pc[2], pc[3]) for t in (TRUTH.get(v[:-1]) for v in seq) if t and t['share'] < 0.8 for pc in t['pieces']])
    return dict(reads=len(seq), reads_placed=len(placed), reads_on_the_contig_in_pieces=sum(1 for v in seq if v[:-1] in TRUTH and TRUTH[v[:-1]]['share'] < 0.8),
                reads_not_on_the_contig=sum(1 for v in seq if v[:-1] not in TRUTH), joins=dict(j),
                layout_length=int(round(total)), reference_steps_sum=int(round(sum(steps))), turns_by_reference=round(sum(steps) / GLEN, 3),
                turns_by_length=round(total / GLEN, 3), step_differences_layout_minus_reference=devs,
                contig_covered=cov, contig_length=GLEN)


def _one(job): return circle(BLOCKS[job[0]][0], BLOCKS[job[0]][1], job[1])


if __name__ == '__main__':
    t0 = time.time(); out = []; private = []; pool = None
    if JOBS > 1:                                   # started before the first solve: the solver's own threads do not survive a fork
        import multiprocessing
        pool = multiprocessing.get_context('fork').Pool(JOBS)
    for bi, (C, reads, glued) in enumerate(BLOCKS):
        H = G.subgraph(C); scc = sorted(nx.strongly_connected_components(H), key=len, reverse=True)
        row = dict(block=bi, reads=len(reads), vertices=len(C), arcs=H.number_of_edges(), both_strands_inside=glued,
                   strongly_connected_parts=[len(x) for x in scc[:6]],
                   reads_on_mito_contig=sum(1 for r in reads if r in TRUTH), reads_placed=sum(1 for r in reads if travel(r + '+')))
        # 1. the problem as it is: one path, free ends
        r, best = linear(C) if o['linear'] == '1' else ({}, None)
        if o['linear'] == '1': row['linear'] = r
        if best:
            row['linear'].update(value=best[0], reads_in_path=len(best[1]), source=best[2])
            if TRUTH: row['linear']['against_reference'] = judge(best[1], False)
        # 2. closed tour, one turn: every read as anchor
        cand = sorted(reads, key=lambda x: -L[x + '+'])
        if o['anchors'] != 'all': cand = cand[:int(o['anchors'])]
        tours = []
        results = pool.map(_one, [(bi, a) for a in cand], chunksize=1) if pool else map(_one, [(bi, a) for a in cand])
        for ar, tour in results:
            ar['anchor'] = len(tours)
            if tour and TRUTH: ar['against_reference'] = judge(tour, True)
            tours.append((ar, tour)); print(json.dumps(ar), flush=True)
        ok = [(ar, t) for ar, t in tours if t]
        row['anchors_tried'] = len(tours); row['anchors_with_a_tour'] = len(ok)
        if ok:
            med = sorted(ar['length'] for ar, _ in ok)[len(ok) // 2]
            common = [x for x in ok if abs(x[0]['length'] - med) <= 0.2 * med]            # tours of about the common length
            bar, bt = max(common, key=lambda x: x[0]['value'])
            canon = lambda t: tuple(t[t.index(min(t)):] + t[:t.index(min(t))])
            kinds = collections.Counter(canon(t) for _, t in ok)
            row['circle'] = dict(bar, median_length_over_anchors=med, anchors_within_20_percent_of_it=len(common),
                                 lengths_set_aside=sorted(ar['length'] for ar, _ in ok if abs(ar['length'] - med) > 0.2 * med),
                                 highest_value_of_all_anchors=round(max(ar['value'] for ar, _ in ok), 1),
                                 distinct_tours=len(kinds), anchors_giving_the_best_tour=kinds[canon(bt)],
                                 lengths_over_anchors=sorted(ar['length'] for ar, _ in ok), values_over_anchors=sorted(round(ar['value'], 1) for ar, _ in ok),
                                 all_proven_and_equal=all(ar.get('both_proven') and ar.get('same_value') for ar, _ in ok) if o['direct'] == '1' else None,
                                 model_before_total=sum(ar['model_before'] for ar, _ in ok), model_pays_total=sum(ar['pays']['model'] for ar, _ in ok),
                                 model_max_hide_total=sum(ar['max_hide']['model'] for ar, _ in ok))
            private.append(dict(block=bi, tour=bt, tour_lengths=[int(L[v]) for v in bt], tour_overlaps=[int(OV[e]) for e in zip(bt, bt[1:] + bt[:1])],
                                linear=best[1] if best else None, all_tours=[t for _, t in ok]))
        row['per_anchor'] = [ar for ar, _ in tours]
        out.append(row)
        print('BLOCK ' + json.dumps({k: v for k, v in row.items() if k != 'per_anchor'}), flush=True)
    if pool: pool.close(); pool.join()
    S = dict(variant=VAR, beta=beta, options=o, graph_reads=len({v[:-1] for v in G}), graph_arcs=G.number_of_edges(),
             blocks=len(BLOCKS), reads_in_blocks=sum(len(b[1]) for b in BLOCKS), seconds_total=round(time.time() - t0, 1), per_block=out)
    json.dump(S, open(PREFIX + '.summary.json', 'w'), indent=1)
    json.dump(dict(summary=S, layouts=private), open(PREFIX + '.json', 'w'))
