"""Random small bidirected graphs: compressed pipeline vs exhaustive search on the uncompressed instance.

    python test_random_bi.py [N=1000] [seed=1] [ablation] [brute|milp|bimilp|cpsat] [big]

Reference value: BiProblem.brute (search on read ends) and, independently, the exhaustive
search on the doubled digraph; both must agree with the compressed result, and the restored path must
be legal on the original instance with the same value.  Without an ablation the reference optimum is
also projected onto the compressed graph and must keep its value (nothing is lost).

ablation: none
          no_kappa     drop all pair corrections
          no_opp       keep corrections only when both edges are crossed in the same direction
          dir_cert     certificate and conflicts as in the single-strand compressor (ignores the mirror image of a block)
          no_cert      accept every hidden block
          no_terminal  drop terminal nodes
With an ablation the run is expected to show failures; that is the point (the tests can see the omission).
"""
import json
import random
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bidirected as BD                                              # noqa: E402
from bidirected import NEG, BiProblem, BiCompressed, compress_bi, flip, OUT, IN   # noqa: E402
from mimo_solve import solve_bruteforce, solve_milp, restore        # noqa: E402
from bi_solve import solve_milp_bi, solve_cpsat, project            # noqa: E402


def brute_doubled(P):
    """Exhaustive search on the doubled digraph."""
    G = P.G; best = [NEG, None]
    succ = {v: list(G.successors(v)) for v in G}

    def dfs(u, val, vis, used, path):
        if P.h[u] != NEG and val + P.h[u] > best[0]: best[0] = val + P.h[u]; best[1] = list(path)
        for x in succ[u]:
            if x in vis: continue
            px = P.phys[x]
            if px is not None and px in used: continue
            vis.add(x); path.append(x)
            if px is not None: used.add(px)
            dfs(x, val + P.w[(u, x)] + P.c[x], vis, used, path)
            vis.discard(x); path.pop()
            if px is not None: used.discard(px)
    for s in G:
        if P.g[s] == NEG: continue
        dfs(s, P.g[s] + P.c[s], {s}, {P.phys[s]} if P.phys[s] is not None else set(), [s])
    return best[0], best[1]


# ---- generators: each returns (reads, [(a, end_a, b, end_b, w)]) ----
def _arc(u, v, w):
    return (u[:-1], OUT[u[-1]], v[:-1], IN[v[-1]], w)


def _relabel(rng, reads, edges):
    """Flip the base orientation of random reads, so that the hidden orientation is not simply '+'."""
    fl = {r for r in reads if rng.random() < 0.5}
    sw = {'L': 'R', 'R': 'L'}
    return reads, [(a, sw[ea] if a in fl else ea, b, sw[eb] if b in fl else eb, w) for a, ea, b, eb, w in edges]


def gen_dna(rng):
    """Reads from both strands of a random genome with direct and inverted repeats;
    edges = exact suffix-prefix overlaps between oriented reads."""
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    rc = lambda x: ''.join(comp[ch] for ch in reversed(x))
    L = rng.randint(220, 400)
    g = [rng.choice('ACGT') for _ in range(L)]
    for _ in range(rng.randint(1, 3)):
        R = rng.randint(25, 70); s = rng.randint(0, L - R); t = rng.randint(0, L - R)
        seg = ''.join(g[s:s + R])
        g[t:t + R] = rc(seg) if rng.random() < 0.6 else seg
    g = ''.join(g)
    n = rng.randint(5, 9)
    seqs = {}
    for i in range(n):
        ln = rng.randint(50, 110); s = rng.randint(0, L - ln); r = g[s:s + ln]
        if rng.random() < 0.5: r = rc(r)
        seqs['%d+' % i] = r; seqs['%d-' % i] = rc(r)
    edges = []; salt = rng.random()
    for u, ru in seqs.items():
        for v, rv in seqs.items():
            if u[:-1] == v[:-1]: continue
            for k in range(min(len(ru), len(rv)) - 1, 11, -1):
                if ru[-k:] == rv[:k]:
                    key = min((u, v), (flip(v), flip(u)))
                    edges.append(_arc(u, v, k + random.Random(hash((salt, key))).randint(-15, 5))); break
    return [str(i) for i in range(n)], edges


def gen_rand(rng):
    n = rng.randint(5, 9); reads = [str(i) for i in range(n)]
    perm = reads[:]; rng.shuffle(perm); edges = []
    for a, b in zip(perm, perm[1:]):
        if rng.random() < 0.9: edges.append((a, rng.choice('LR'), b, rng.choice('LR'), rng.randint(-6, 20)))
    for _ in range(rng.randint(0, int(1.5 * n))):
        a, b = rng.sample(reads, 2); edges.append((a, rng.choice('LR'), b, rng.choice('LR'), rng.randint(-6, 20)))
    return reads, edges


def gen_struct(rng):
    """Overlap-like: chains with skips joined in series, a few long-range repeat edges, and a few edges
    that join reads in opposite orientation (inverted repeat)."""
    k = rng.randint(2, 3); segs = []; nid = 0; edges = []
    W = lambda: rng.randint(-8, 25)
    for _ in range(k):
        L = rng.randint(2, 5); seg = [str(i) for i in range(nid, nid + L)]; nid += L; segs.append(seg)
        for a, b in zip(seg, seg[1:]): edges.append(_arc(a + '+', b + '+', W()))
        for i in range(L - 2):
            if rng.random() < 0.35: edges.append(_arc(seg[i] + '+', seg[i + 2] + '+', W()))
    reads = [str(i) for i in range(nid)]
    for a, b in zip(segs, segs[1:]):
        if rng.random() < 0.8: edges.append(_arc(a[-1] + '+', b[0] + '+', W()))
    for _ in range(rng.randint(1, 3)):
        a, b = rng.sample(reads, 2); edges.append(_arc(a + '+', b + '+', W()))
    for _ in range(rng.randint(0, 3)):
        a, b = rng.sample(reads, 2); edges.append(_arc(a + '+', b + '-', W()) if rng.random() < 0.5 else _arc(a + '-', b + '+', W()))
    return _relabel(rng, reads, edges)


def gen_invrep(rng):
    """Like complex144: two chains whose copies of a repeat are inverted.  Reads next to the junction
    overlap both in the same and in the opposite orientation; cross edges join the two chains head to head."""
    la = rng.randint(3, 6); lb = rng.randint(3, 6); edges = []
    A = [str(i) for i in range(la)]; B = [str(i) for i in range(la, la + lb)]
    W = lambda: rng.randint(-5, 25)
    for ch in (A, B):
        for a, b in zip(ch, ch[1:]): edges.append(_arc(a + '+', b + '+', W()))
        for i in range(len(ch) - 2):
            if rng.random() < 0.3: edges.append(_arc(ch[i] + '+', ch[i + 2] + '+', W()))
    edges.append(_arc(A[-1] + '+', B[0] + '+', W()))
    if rng.random() < 0.7: edges.append(_arc(A[-1] + '+', B[0] + '-', W()))          # same pair, both orientations
    for _ in range(rng.randint(1, 4)):                                               # inverted-repeat edges
        a = rng.choice(A); b = rng.choice(B)
        edges.append(_arc(a + '+', b + '-', W()) if rng.random() < 0.5 else _arc(a + '-', b + '+', W()))
    for _ in range(rng.randint(0, 2)):                                               # direct-repeat edges
        a, b = rng.sample(A + B, 2); edges.append(_arc(a + '+', b + '+', W()))
    return _relabel(rng, A + B, edges)


def gen_cross(rng):
    """Two or three parallel chains with cross links, a back edge or two and an orientation-switching edge:
    makes hidden blocks with several entries and exits, crossed in both directions."""
    k = rng.randint(2, 3); chains = []; nid = 0; edges = []
    W = lambda: rng.randint(-8, 25)
    for _ in range(k):
        L = rng.randint(2, 4); ch = [str(i) for i in range(nid, nid + L)]; nid += L; chains.append(ch)
        for a, b in zip(ch, ch[1:]): edges.append(_arc(a + '+', b + '+', W()))
    for _ in range(rng.randint(2, 5)):
        a, b = rng.sample(range(k), 2)
        i = rng.randrange(len(chains[a])); j = rng.randrange(len(chains[b]))
        if i <= j: edges.append(_arc(chains[a][i] + '+', chains[b][j] + '+', W()))
    allv = [v for ch in chains for v in ch]
    for _ in range(rng.randint(1, 2)):
        a, b = rng.sample(allv, 2); edges.append(_arc(a + '+', b + '+', W()))
    for _ in range(rng.randint(0, 2)):
        a, b = rng.sample(allv, 2); edges.append(_arc(a + '+', b + '-', W()) if rng.random() < 0.5 else _arc(a + '-', b + '+', W()))
    return _relabel(rng, allv, edges)


def gen_big(rng):
    """Larger (12-17 reads): a long backbone with skips, one stretch whose repeat copy is inverted, a few
    direct-repeat edges forwards and backwards and a few inverted-repeat edges.  Sparse enough for brute force."""
    n = rng.randint(12, 17); V = [str(i) for i in range(n)]; edges = []
    W = lambda: rng.randint(-8, 25)
    for i in range(n - 1):
        if rng.random() < 0.93: edges.append(_arc(V[i] + '+', V[i + 1] + '+', W()))
        if i + 2 < n and rng.random() < 0.25: edges.append(_arc(V[i] + '+', V[i + 2] + '+', W()))
    for _ in range(rng.randint(1, 3)):
        a, b = rng.sample(range(n), 2); edges.append(_arc(V[a] + '+', V[b] + '+', W()))
    for _ in range(rng.randint(1, 4)):
        a, b = rng.sample(range(n), 2)
        edges.append(_arc(V[a] + '+', V[b] + '-', W()) if rng.random() < 0.5 else _arc(V[a] + '-', V[b] + '+', W()))
    if rng.random() < 0.5:                                   # a neighbouring pair that overlaps both ways
        i = rng.randrange(n - 1); edges.append(_arc(V[i] + '+', V[i + 1] + '-', W()))
    return _relabel(rng, V, edges)


BIG = False
GEN = dict(dna=gen_dna, rand=gen_rand, struct=gen_struct, invrep=gen_invrep, cross=gen_cross, big=gen_big)


def make(rng):
    kind = 'big' if BIG else rng.choice(['dna', 'rand', 'struct', 'struct', 'invrep', 'invrep', 'cross', 'cross'])
    reads, edges = GEN[kind](rng)
    lam = rng.choice([0, 0, 1, 5, 30, 1000])
    c = {r: lam + (rng.randint(-3, 3) if rng.random() < 0.3 else 0) for r in reads}
    tau = None; r = rng.random()
    if r < 0.12:                                   # both terminals fixed
        a, b = rng.sample(reads, 2)
        tau = {(a, rng.choice('LR')): 0.0, (b, rng.choice('LR')): 0.0}
    elif r < 0.24:                                 # some ends closed
        tau = {(x, e): 0.0 for x in reads for e in 'LR' if rng.random() < 0.6}
    elif r < 0.34:                                 # prizes: free ends everywhere, bonus or penalty on a few
        tau = {(x, e): float(rng.choice([0, 0, 0, -7, 9, 40])) for x in reads for e in 'LR'}
    return kind, BiProblem(reads, edges, c, tau)


def run(N=1000, seed=1, ablation='none', solver='brute'):
    rng = random.Random(seed); t0 = time.time()
    kw = {}
    if ablation == 'dir_cert': kw['mirror_aware'] = False
    if ablation == 'no_cert': kw['certify'] = False
    fails = 0
    agg = dict(instances=0, with_hidden=0, reads=0, edges=0, hidden=0, compressed_nodes=0, terminal_nodes=0,
               blocks=0, corrections=0, forbidden=0, used_terminal=0, used_correction=0, used_both_directions=0,
               used_opposite_correction=0)
    for it in range(N):
        kind, BP = make(rng)
        ref, refp = BP.brute()
        ref2, _ = brute_doubled(BP.oriented())
        assert ref == ref2 or abs(ref - ref2) < 1e-9, ('the two reference searches disagree', it, ref, ref2)
        K = compress_bi(BP, **kw)
        K = BiCompressed.from_json(json.loads(json.dumps(K.to_json())))
        if ablation == 'no_kappa': K.pairs = {k: 0.0 for k in K.pairs}
        if ablation == 'no_terminal':
            term = {v for v, d in K.nodes.items() if d['kind'] == 'terminal'}
            K.edges = [e for e in K.edges if e['a'] not in term and e['b'] not in term]
            for v in term: K.nodes.pop(v)
            ids = {e['id'] for e in K.edges}
            K.pairs = {k: v for k, v in K.pairs.items() if k[0] in ids and k[1] in ids}
        D = K.expand()
        if ablation == 'no_opp': D.pairs = {(p, q): (k if p % 2 == q % 2 else 0.0) for (p, q), k in D.pairs.items()}
        if solver == 'brute': val, sol = solve_bruteforce(D)
        elif solver == 'bimilp': val, sol, _ = solve_milp_bi(K)
        elif solver == 'cpsat': val, sol, _ = solve_cpsat(D, workers=1)
        else: val, sol, _ = solve_milp(D)
        ok = (val == ref) or (val != NEG and ref != NEG and abs(val - ref) < 1e-6)
        path = None
        if sol is not None:
            try:
                path = restore(D, sol); pv, why = BP.value(path)
            except AssertionError as ex:                     # only reachable with an ablation
                pv, why = NEG, 'restore failed: %s' % ex
            ok = ok and why == 'ok' and abs(pv - val) < 1e-6
            used = set(sol['edges']); by = {e['id']: e for e in D.edges}
            if D.nodes[sol['start']]['kind'] != 'orig' or any(D.nodes[by[i]['v']]['kind'] != 'orig' for i in used):
                agg['used_terminal'] += 1
            dirs = {}
            for i in used:
                if by[i]['via'] is not None: dirs.setdefault(by[i]['via'], set()).add(i % 2)
            agg['used_both_directions'] += any(len(d) == 2 for d in dirs.values())
            hit = [(p, q) for (p, q), k in D.pairs.items() if p in used and q in used and k < 0]
            agg['used_correction'] += bool(hit)
            agg['used_opposite_correction'] += any(p % 2 != q % 2 for p, q in hit)
        if ablation == 'none' and refp is not None:
            _, pv2 = project(K, refp, D)
            if pv2 == NEG or abs(pv2 - ref) > 1e-6: ok = False; print('PROJECTION', it, kind, ref, pv2)
        if not ok:
            fails += 1
            if fails <= 5: print('FAIL', it, kind, 'ref', ref, refp, 'got', val, path)
        st = K.stats
        agg['instances'] += 1; agg['with_hidden'] += st['hidden'] > 0; agg['hidden'] += st['hidden']
        agg['reads'] += len(BP.reads); agg['edges'] += BP.n_edges
        agg['compressed_nodes'] += len(K.nodes); agg['terminal_nodes'] += sum(1 for d in K.nodes.values() if d['kind'] == 'terminal')
        agg['blocks'] += st['hidden_blocks']
        agg['corrections'] += st['pair_corrections']; agg['forbidden'] += st['forbidden_pairs']
    agg.update(failures=fails, ablation=ablation, seed=seed, solver=solver, seconds=round(time.time() - t0, 1))
    print(json.dumps(agg))
    return fails


if __name__ == '__main__':
    if len(sys.argv) > 5 and sys.argv[5] == 'big': BIG = True
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, int(sys.argv[2]) if len(sys.argv) > 2 else 1,
        sys.argv[3] if len(sys.argv) > 3 else 'none', sys.argv[4] if len(sys.argv) > 4 else 'brute')
