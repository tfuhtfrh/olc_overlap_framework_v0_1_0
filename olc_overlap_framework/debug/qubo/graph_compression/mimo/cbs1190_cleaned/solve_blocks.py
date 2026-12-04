"""Compress and solve every block of a scored overlap graph, and judge the layouts against the reference.

    python solve_blocks.py <mimo dir> <scored.json> <unvoted|voted> <out prefix> [key=value ...]
    keys: tl=300 (seconds per MILP)  jobs=3  min_reads=5  direct=1 (also solve the uncompressed model)
          fast_above=3000 (blocks with more vertices are compressed with one strategy only)  solve_above=0 (skip MILP above this many vertices, 0 = never skip)
          more=1 (after the best path of a block: take its reads out and solve what is left, repeatedly; not for blocks above fast_above)
          reuse=1 (do not solve: take the layouts from an earlier <prefix>.json and only redo the comparison with the reference)

A block is a weak component with >= min_reads reads; of a block and its mirror image only one is kept, a block that
holds both orientations of its reads ("glued") is kept whole and compressed in two-strand mode.
The problem per block: one simple path, each read at most once (either orientation), free ends, not every read has to
be used, value = sum over used reads of beta * length + sum over adjacent pairs of S (scored.json, see score.py).

For each block: compression twice (hide as much as possible / hide only blocks that pay), then HiGHS on the compressed
model (the second one) and on the uncompressed model; the compressed solution is restored and re-valued on the block.
The objective asks for ONE path per block.  A block that holds more than one chromosome arm cannot be covered by one
path, so with more=1 the reads of the best path are taken out and what is left is solved again, until no component with
>= min_reads reads remains.  That is a greedy add-on of this script, not part of the objective; both results are reported.
The reference only judges the result (see judge): reads with >= 80 % of their length aligned have a position; each
is compared with the previous such read of the layout: same chromosome, same direction, distance as in the layout.

Writes <prefix>.json (everything, with read names: not for the public repository) and <prefix>.summary.json (numbers only).
"""
import sys, json, time, collections, multiprocessing as mp
sys.path.insert(0, sys.argv[1])
import networkx as nx                                            # noqa: E402
from mimo_compress import NEG, Problem, Compressed, compress     # noqa: E402
from mimo_solve import solve_milp, restore                       # noqa: E402
from mimo_strand import compress_strand, strand_structure        # noqa: E402

SCORED, VAR, PREFIX = sys.argv[2:5]
o = dict(tl='300', jobs='3', min_reads='5', direct='1', fast_above='3000', solve_above='0', more='1', reuse='0')
o.update(a.split('=', 1) for a in sys.argv[5:])
TL = float(o['tl']); MINR = int(o['min_reads']); FAST = int(o['fast_above']); SKIP = int(o['solve_above'])
sc = json.load(open(SCORED)); beta = sc['params']['beta'][VAR]; col = 3 if VAR == 'unvoted' else 4
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = sc['nodes']; TRUTH = sc['truth']
G = nx.DiGraph(); G.add_nodes_from(L); W = {}; OV = {}; TRUE = {}
for a in sc['arcs']:
    u, v = a[0], a[1]
    if u[:-1] == v[:-1]: continue
    G.add_edge(u, v); W[(u, v)] = a[col]; OV[(u, v)] = a[2]; TRUE[(u, v)] = a[5]
BLOCKS = []; seen = set(); small = 0
for C in sorted(nx.weakly_connected_components(G), key=lambda c: min(c)):
    reads = frozenset(x[:-1] for x in C)
    if reads in seen: continue
    seen.add(reads)
    if len(reads) < MINR: small += len(reads); continue
    BLOCKS.append((sorted(C), len(reads), len(reads) * 2 == len(C)))
BLOCKS.sort(key=lambda b: -b[1])


def model(K): return len(K.nodes) + len(K.edges) + len(K.pairs)


def solve_models(Q, K, want_direct):
    """HiGHS on the compressed model and, if asked, on the uncompressed one.  Returns ({name: row}, best (value, path, name))."""
    rows = {}; best = None
    runs = [('compressed', K)] + ([('direct', compress(Q, hidden=set()))] if want_direct else [])
    for name, M in runs:
        t = time.time()
        try: val, sol, st = solve_milp(M, TL)
        except Exception as ex: rows[name] = dict(error=repr(ex)[:200], seconds=round(time.time() - t, 1)); continue
        row = dict(value=None if val == NEG else val, optimal=bool(st.get('optimal')), status=str(st.get('status')), bound=st.get('bound'), seconds=round(time.time() - t, 1))
        if sol is not None:
            path = restore(M, sol); v0, why = Q.value(path)
            row.update(reads_used=len(path), check=why, revalued=v0, consistent=bool(why == 'ok' and abs(v0 - val) <= 1e-6 * max(1.0, abs(val))))
            if best is None or v0 > best[0]: best = (v0, path, name)
        rows[name] = row
    if 'value' in rows.get('compressed', {}) and 'value' in rows.get('direct', {}):
        a, b = rows['compressed'], rows['direct']
        rows['both_proven'] = bool(a['optimal'] and b['optimal'])
        rows['same_value'] = bool(a['value'] is not None and b['value'] is not None and abs(a['value'] - b['value']) <= 1e-6 * max(1.0, abs(b['value'])))
    return rows, best


def problem(C):
    H = G.subgraph(C)
    return Problem(H, {e: W[e] for e in H.edges()}, {v: beta * L[v] for v in C}, {v: v[:-1] for v in C}), H


def one(i):
    C, nreads, glued = BLOCKS[i]; Q, H = problem(C)
    r = dict(block=i, reads=nreads, vertices=len(C), arcs=H.number_of_edges(), glued=glued, two_strand=bool(strand_structure(Q)[1]))
    kw = dict(fvs=('greedy',), strategies=('min',), max_cut=150) if len(C) > FAST else {}
    Ks = {}
    for name, sa in (('max_hide', False), ('pays', True)):
        t = time.time(); K = compress_strand(Q, size_aware=sa, **kw)
        K = Compressed.from_json(json.loads(json.dumps(K.to_json()))); Ks[name] = K
        r[name] = dict(nodes=len(K.nodes), edges=len(K.edges), pairs=len(K.pairs), forbidden=sum(1 for k in K.pairs.values() if k == NEG),
                       hidden=K.stats.get('hidden'), model=model(K), seconds=round(time.time() - t, 1))
    r['model_before'] = len(C) + H.number_of_edges()
    if SKIP and len(C) > SKIP: return r
    rows, best = solve_models(Q, Ks['pays'], o['direct'] == '1'); r.update(rows)
    if not best: return r
    r['layout'] = dict(value=best[0], path=best[1], source=best[2])
    if o['more'] != '1' or len(C) > FAST: return r
    # more layouts from the same block: take the reads of the best path out and solve what is left, again and again
    used = lambda P: set(P) | {flip(v) for v in P}
    more = []; stack = [set(C) - used(best[1])]
    while stack:
        rest = stack.pop(); seen_ = set()
        for D in sorted(nx.weakly_connected_components(G.subgraph(rest)), key=lambda c: min(c)):
            reads = frozenset(x[:-1] for x in D)
            if len(reads) < MINR or reads in seen_: continue
            seen_.add(reads); Q2, H2 = problem(sorted(D))
            K2 = compress_strand(Q2, size_aware=True); K2 = Compressed.from_json(json.loads(json.dumps(K2.to_json())))
            rows2, best2 = solve_models(Q2, K2, o['direct'] == '1')
            if not best2 or len(best2[1]) < 2: continue
            more.append(dict(reads=len(reads), vertices=len(D), model_before=len(D) + H2.number_of_edges(), model=model(K2), value=best2[0], path=best2[1],
                             both_proven=rows2.get('both_proven'), same_value=rows2.get('same_value')))
            stack.append(set(D) - used(best2[1]))
    r['more_layouts'] = more
    return r


def travel(v):
    """(direction of travel on the reference, position along that direction, contig) of an oriented read"""
    b = TRUTH.get(v[:-1])
    if b is None: return None
    d = b[3] * (1 if v[-1] == '+' else -1)
    return d, b[0], (b[1] if d == 1 else -b[2])


def union(iv):
    tot = 0; end = None
    for s, e in sorted(iv):
        if end is None or s > end: tot += e - s; end = e
        elif e > end: tot += e - end; end = e
    return tot


def covered(reads):
    cov = collections.defaultdict(list)
    for r in reads:
        b = TRUTH.get(r)
        if b: cov[b[0]].append((b[1], b[2]))
    return {c: union(iv) for c, iv in cov.items()}


def offset(u, v):
    """for two adjacent reads on the same contig travelling the same way: (how far v sits from where the overlap puts it,
    contig, reference interval that holds both reads); None otherwise"""
    a, b = travel(u), travel(v)
    if a is None or b is None or a[0] != b[0] or a[1] != b[1]: return None
    tu, tv = TRUTH[u[:-1]], TRUTH[v[:-1]]
    return (b[2] - a[2]) - (L[u] - OV[(u, v)]), a[1], min(tu[1], tv[1]), max(tu[2], tv[2])


OFFS = collections.defaultdict(list)            # every arc of the graph that the reference calls a jump
for _e, _t in TRUE.items():
    if not _t:
        _x = offset(*_e)
        if _x: OFFS[_x[1]].append((_x[0], _x[2], _x[3], frozenset((_e[0][:-1], _e[1][:-1]))))


def seen_by_others(dev, contig, lo, hi, me):
    """number of OTHER reads that show the same offset (within 1 kb) at the same place of the reference"""
    others = set()
    for d, l, h, reads in OFFS[contig]:
        if abs(d - dev) <= 1000 and l < hi and h > lo: others |= reads - me
    return len(others)


def span_stats(segs):
    """segments: how many, and how much of the reference each spans (on the contig most of its reads sit on)"""
    spans = []
    for S in segs:
        per = collections.defaultdict(list)
        for v in S:
            b = TRUTH.get(v[:-1])
            if b: per[b[0]].append((b[1], b[2]))
        if per:
            ctg = max(per, key=lambda c: len(per[c])); spans.append(max(e for s, e in per[ctg]) - min(s for s, e in per[ctg]))
    spans.sort(reverse=True); half = sum(spans) / 2; acc = 0; n50 = 0
    for x in spans:
        acc += x
        if acc >= half: n50 = x; break
    return dict(segments=len(segs), span_largest=round(spans[0]) if spans else 0, span_n50=round(n50), spans_100kb_plus=sum(1 for x in spans if x >= 100000))


def judge(paths):
    """Joins, segments, reference covered by the reads of the layouts.

    A layout is checked along its reads that have a reference position: each such read against the previous one, which
    is its neighbour or sits a few reads back when the reads between them have no position (a read made of two
    unrelated halves has none).  The pair is consistent when both are on the same chromosome, travel the same way, and
    the distance on the reference equals the distance in the layout within 1 kb + 5 %.  For neighbours this is the
    test of the objective-design code.
    Segments are counted twice: layouts cut at every pair the reference calls wrong ("every_difference"), and cut only
    at those that are not a same-chromosome offset which other reads show too ("unshared_only").  The second count
    treats an offset that several reads agree on as a difference between this strain and the reference."""
    j = collections.Counter(); kinds = collections.Counter(); length = 0.0; nreads = 0; off = collections.Counter()
    seen = collections.Counter(); kb = []; segs = []; segs2 = []; unplaced = 0; far = collections.Counter()
    for P in paths:
        st = [0.0]
        for e in zip(P, P[1:]): st.append(st[-1] + L[e[0]] - OV[e])
        nreads += len(P); length += st[-1] + L[P[-1]]
        cur = []; cur2 = []; last = None
        for i, v in enumerate(P):
            b = travel(v)
            if b is None: unplaced += 1; cur.append(v); cur2.append(v); continue
            if last is None: cur.append(v); cur2.append(v); last = i; continue
            u = P[last]; a = travel(u); dlay = st[i] - st[last]; shared = False; kind = None
            if a[1] != b[1]: kind = 'other chromosome'
            elif a[0] != b[0]: kind = 'direction flips'
            else:
                signed = (b[2] - a[2]) - dlay
                if abs(signed) > 1000 + 0.05 * dlay: kind = 'jump on the same chromosome'
            if last != i - 1: far['pairs with unplaced reads between'] += 1; far['of them wrong'] += kind is not None
            if kind is None: j['consistent'] += 1; cur.append(v); cur2.append(v); last = i; continue
            j['wrong'] += 1; kinds[kind] += 1
            if kind.startswith('jump'):
                tu, tv = TRUTH[u[:-1]], TRUTH[v[:-1]]; dev = abs(signed); kb.append(int(round(signed / 1000.0)))
                shared = seen_by_others(signed, a[1], min(tu[1], tv[1]), max(tu[2], tv[2]), {u[:-1], v[:-1]}) >= 2
                seen['same offset shown by >= 2 other reads' if shared else 'not shown by other reads'] += 1
                off['under 5 kb' if dev < 5000 else '5 to 20 kb' if dev < 20000 else '20 to 100 kb' if dev < 100000 else 'over 100 kb'] += 1
            segs.append(cur); cur = [v]
            if shared: cur2.append(v)
            else: segs2.append(cur2); cur2 = [v]
            last = i
        segs.append(cur); segs2.append(cur2)
    cov = covered({v[:-1] for P in paths for v in P})
    return dict(layouts=len(paths), reads_used=nreads, reads_without_position=unplaced, layout_length=round(length), joins=dict(j), wrong_kinds=dict(kinds),
                across_unplaced=dict(far), jump_sizes=dict(off), jumps_by_other_reads=dict(seen), jump_offsets_kb=sorted(kb),
                segments_every_difference=span_stats(segs), segments_unshared_only=span_stats(segs2),
                reference_covered=round(sum(cov.values())), reference_covered_by_contig={c: round(x) for c, x in sorted(cov.items())})


if __name__ == '__main__':
    t0 = time.time()
    print('graph: %d reads, %d arcs scored; %d blocks with >= %d reads (%d glued), %d reads in smaller components; variant %s, beta %.4g' % (
        len({v[:-1] for v in G}), G.number_of_edges(), len(BLOCKS), MINR, sum(1 for b in BLOCKS if b[2]), small, VAR, beta), flush=True)
    res = [None] * len(BLOCKS)
    if o['reuse'] == '1':
        old = json.load(open(PREFIX + '.json')); o = old['summary']['options']; t0 = time.time() - old['summary'].get('seconds_total', 0.0)
        for r, lay, more in zip(old['summary']['per_block'], old['layouts'], old['more_layouts']):
            r = dict(r); r.pop('reference', None)
            if lay: r['layout'] = lay
            r['more_layouts'] = more; res[r['block']] = r
            if not more and 'more_layouts' in r and o.get('more') != '1': del r['more_layouts']
    with mp.Pool(int(o['jobs'])) as pool:
        for r in pool.imap_unordered(one, range(len(BLOCKS)) if res[0] is None else []):
            res[r['block']] = r
            show = {k: v for k, v in r.items() if k not in ('layout', 'more_layouts')}
            if 'more_layouts' in r: show['more_layouts'] = [dict(reads_used=len(m['path']), value=m['value'], both_proven=m['both_proven'], same_value=m['same_value']) for m in r['more_layouts']]
            if 'layout' in r: show['layout_reads'] = len(r['layout']['path']); show['layout_from'] = r['layout']['source']
            print(json.dumps(show), flush=True)
    paths = [r['layout']['path'] for r in res if 'layout' in r]
    tot = lambda f: sum(f(r) for r in res)
    S = dict(variant=VAR, beta=beta, options=o, blocks=len(res), glued_blocks=sum(1 for r in res if r['glued']),
             reads_in_blocks=tot(lambda r: r['reads']), reads_in_smaller_components=small,
             model_before=tot(lambda r: r['model_before']), vertices=tot(lambda r: r['vertices']), arcs=tot(lambda r: r['arcs']))
    for name in ('max_hide', 'pays'):
        S[name] = {k: tot(lambda r: r[name][k]) for k in ('nodes', 'edges', 'pairs', 'forbidden', 'hidden', 'model')}
        S[name]['change'] = round(S[name]['model'] / S['model_before'] - 1, 4); S[name]['seconds'] = round(tot(lambda r: r[name]['seconds']), 1)
    solved = [r for r in res if 'compressed' in r and 'value' in r['compressed']]
    S['solve'] = dict(blocks_tried=len(solved),
                      compressed_proven=sum(1 for r in solved if r['compressed']['optimal']),
                      direct_proven=sum(1 for r in solved if r.get('direct', {}).get('optimal')),
                      both_proven=sum(1 for r in solved if r.get('both_proven')),
                      both_proven_and_equal=sum(1 for r in solved if r.get('both_proven') and r.get('same_value')),
                      both_proven_but_different=sum(1 for r in solved if r.get('both_proven') and not r.get('same_value')),
                      restored_value_differs=sum(1 for r in solved for n in ('compressed', 'direct') if r.get(n, {}).get('consistent') is False),
                      no_layout=sum(1 for r in res if 'layout' not in r),
                      seconds_compressed=round(sum(r['compressed']['seconds'] for r in solved), 1),
                      seconds_direct=round(sum(r.get('direct', {}).get('seconds', 0) for r in solved), 1),
                      value_total=sum(r['layout']['value'] for r in res if 'layout' in r))
    S['against_reference'] = judge(paths) if paths else None
    more = [m for r in res for m in r.get('more_layouts', [])]
    S['more_layouts'] = dict(layouts=len(more), solved_both_ways=sum(1 for m in more if m['both_proven'] is not None),
                             both_proven_and_equal=sum(1 for m in more if m['both_proven'] and m['same_value']),
                             both_proven_but_different=sum(1 for m in more if m['both_proven'] and not m['same_value']),
                             value_total=sum(m['value'] for m in more))
    S['against_reference_with_more_layouts'] = judge(paths + [m['path'] for m in more]) if paths else None
    for r in res:                               # what the reference says about each block (all its reads, and its layout)
        reads = {v[:-1] for v in BLOCKS[r['block']][0]}; per = collections.Counter(TRUTH[x][0] for x in reads if x in TRUTH)
        r['reference'] = dict(reads_with_position=sum(per.values()), reads_by_contig=dict(per.most_common()), covered=round(sum(covered(reads).values())))
        if 'layout' in r:
            jr = judge([r['layout']['path']])
            r['reference'].update(layout_reads=jr['reads_used'], layout_length=jr['layout_length'], layout_covered=jr['reference_covered'], layout_joins=jr['joins'], layout_wrong_kinds=jr['wrong_kinds'], layout_jump_sizes=jr['jump_sizes'], layout_jumps_by_other_reads=jr['jumps_by_other_reads'],
                                  layout_reads_without_position=jr['reads_without_position'], layout_segments=jr['segments_unshared_only']['segments'])
    bc = covered({v[:-1] for b in BLOCKS for v in b[0]})
    S['blocks_reference_covered'] = round(sum(bc.values())); S['blocks_reference_covered_by_contig'] = {c: round(x) for c, x in sorted(bc.items())}
    S['blocks_on_more_than_one_contig'] = sum(1 for r in res if len([c for c, n in r['reference']['reads_by_contig'].items() if n >= 2]) > 1)
    S['reads_with_reference_position'] = len(TRUTH); S['seconds_total'] = round(time.time() - t0, 1)
    S['per_block'] = [dict({k: v for k, v in r.items() if k not in ('layout', 'more_layouts')},
                           more_layouts=[{k: v for k, v in m.items() if k != 'path'} for m in r.get('more_layouts', [])]) for r in res]
    json.dump(S, open(PREFIX + '.summary.json', 'w'), indent=1)
    json.dump(dict(summary=S, layouts=[r.get('layout') for r in res], more_layouts=[r.get('more_layouts', []) for r in res]), open(PREFIX + '.json', 'w'))
    print('SUMMARY ' + json.dumps({k: v for k, v in S.items() if k != 'per_block'}), flush=True)
