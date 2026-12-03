"""Random small two-strand graphs (both orientations of every read, coupled by cross edges):
two-strand compression vs brute force on the original graph.

    python test_strand.py [N=1000] [seed=1] [ablation] [brute|milp] [big] [selfcheck] [size_aware]

selfcheck: also compare the bit-mask certificate in mimo_strand with the plain definition on every group.
size_aware: use the selection that only hides blocks which make the model smaller.

ablation: none | no_cross (drop corrections between a component and its mirror) | no_kappa (drop all
          corrections) | no_cert (accept every hidden component) | no_virtual (drop virtual start / end)
With an ablation the run is expected to show failures.
"""
import json
import random
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimo_compress import NEG, Problem, Compressed                   # noqa: E402
from mimo_solve import solve_bruteforce, solve_milp, restore        # noqa: E402
from mimo_strand import compress_strand, strand_structure           # noqa: E402
from pipeline import drop_mirror_components                          # noqa: E402
import test_random as T1                                             # noqa: E402

flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')


def doubled(rng, H, w, n_cross):
    """Mirror double of a one-strand graph: v -> 'v+' with H's edges, 'v-' with the reversed edges, then a
    few cross edges (each with its mirror).  Some reads are then renamed so that side 0 is not always '+'."""
    G = nx.DiGraph(); W = {}
    for v in H: G.add_node(v + '+'); G.add_node(v + '-')

    def add(a, b, x):
        if a[:-1] == b[:-1]: return
        if G.has_edge(a, b): return
        G.add_edge(a, b); G.add_edge(flip(b), flip(a)); W[(a, b)] = x; W[(flip(b), flip(a))] = x
    for a, b in H.edges(): add(a + '+', b + '+', w[(a, b)])
    V = sorted(H)
    for _ in range(n_cross):
        a, b = rng.sample(V, 2); add(a + '+', b + '-', rng.randint(-8, 25))
    swap = {v for v in V if rng.random() < 0.4}
    ren = {x: (flip(x) if x[:-1] in swap else x) for x in G}
    G2 = nx.DiGraph(); G2.add_nodes_from(ren.values()); G2.add_edges_from((ren[a], ren[b]) for a, b in G.edges())
    return G2, {(ren[a], ren[b]): x for (a, b), x in W.items()}


def gen_chain(rng):
    """backbone with skips and one or two repeat edges, 6-10 reads"""
    n = rng.randint(6, 10); V = [str(i) for i in range(n)]; G = nx.DiGraph(); G.add_nodes_from(V)
    for i in range(n - 1):
        if rng.random() < 0.93: G.add_edge(V[i], V[i + 1])
        if i + 2 < n and rng.random() < 0.3: G.add_edge(V[i], V[i + 2])
    for _ in range(rng.randint(0, 2)):
        a, b = rng.sample(range(n), 2); G.add_edge(V[a], V[b])
    return G, {(a, b): rng.randint(-8, 25) for a, b in G.edges()}, None


def gen_double(rng, small=True):
    while True:
        gen = rng.choice([T1.gen_struct, T1.gen_dag_cross, T1.gen_random, gen_chain, gen_chain])
        H, w, _ = gen(rng)
        if len(H) <= (10 if small else 12): break
    r = rng.random()
    return doubled(rng, H, w, 0 if r < 0.1 else rng.randint(1, 2) if r < 0.75 else rng.randint(3, 5))


def gen_dna2(rng):
    """Reads from both strands of a random genome with direct and inverted repeats; edges = exact overlaps."""
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    rcs = lambda x: ''.join(comp[ch] for ch in reversed(x))
    L = rng.randint(250, 420)
    g = [rng.choice('ACGT') for _ in range(L)]
    for _ in range(rng.randint(1, 3)):
        R = rng.randint(25, 70); s = rng.randint(0, L - R); t = rng.randint(0, L - R)
        seg = ''.join(g[s:s + R])
        g[t:t + R] = rcs(seg) if rng.random() < 0.6 else seg
    g = ''.join(g)
    nodes = {}
    for i in range(rng.randint(5, 9)):
        ln = rng.randint(50, 110); s = rng.randint(0, L - ln); r = g[s:s + ln]
        if rng.random() < 0.5: r = rcs(r)
        nodes['%d+' % i] = r; nodes['%d-' % i] = rcs(r)
    G = nx.DiGraph(); G.add_nodes_from(nodes)
    for u, ru in nodes.items():
        for v, rv in nodes.items():
            if u[:-1] == v[:-1]: continue
            for k in range(min(len(ru), len(rv)) - 1, 11, -1):
                if ru[-k:] == rv[:k]: G.add_edge(u, v, ov=k); break
    w = {}; salt = rng.random()
    for a, b, d in G.edges(data=True):
        key = min((a, b), (flip(b), flip(a)))
        w[(a, b)] = d['ov'] + random.Random(hash((salt, key))).randint(-15, 5)
    return G, w


BIG = False
SIZE_AWARE = False


def gen_big2(rng):
    """16-22 reads on a backbone with skips and repeat edges (test_random.gen_big), doubled, 1-3 cross edges,
    plus sometimes an inverted repeat: a run of reads that also overlaps another run in the other orientation."""
    H, w, _ = T1.gen_big(rng)
    G, W = doubled(rng, H, w, rng.randint(1, 3))
    if rng.random() < 0.4:
        n = len(H); L = rng.randint(2, 4); i = rng.randint(0, n - 2 * L - 1); j = rng.randint(i + L, n - L)
        face = {v[:-1]: v for v in G if v[-1] == '+'}
        for k in range(L):                                 # read i+k in one orientation meets read j+L-1-k in the other
            a = face[str(i + k)]; b = flip(face[str(j + L - 1 - k)])
            for x, y in ((a, b), (b, a)):
                if rng.random() < 0.6 and not G.has_edge(x, y):
                    wt = rng.randint(-8, 25)
                    G.add_edge(x, y); G.add_edge(flip(y), flip(x)); W[(x, y)] = wt; W[(flip(y), flip(x))] = wt
    return G, W


def make(rng):
    kind = 'big2' if BIG else rng.choice(['double', 'double', 'double', 'dna2'])
    G, w = gen_big2(rng) if BIG else gen_dna2(rng) if kind == 'dna2' else gen_double(rng)
    lam = rng.choice([0, 0, 1, 5, 30, 1000])
    reads = sorted({v[:-1] for v in G})
    cr = {r: lam + (rng.randint(-3, 3) if rng.random() < 0.3 else 0) for r in reads}
    c = {v: cr[v[:-1]] for v in G}
    if rng.random() < 0.05:                                # not symmetric: must fall back to "both faces visible"
        v = rng.choice(sorted(G)); c[v] += 1; kind += '_asym'
    start = end = None
    r = rng.random(); V = sorted(G)
    if r < 0.10: start = rng.choice(V)
    elif r < 0.20: end = rng.choice(V)
    elif r < 0.28: start, end = rng.sample(V, 2)
    return kind, Problem(G, w, c, {v: v[:-1] for v in G}, start, end)


def run(N=1000, seed=1, ablation='none', solver='brute'):
    rng = random.Random(seed); t0 = time.time()
    fails = 0
    agg = dict(instances=0, symmetric=0, with_hidden=0, hidden=0, vertices=0, compressed_nodes=0, components=0,
               two_face_reads=0, corrections=0, forbidden=0, cross_pairs=0, virtual=0, used_virtual=0,
               used_correction=0, used_cross_correction=0)
    for it in range(N):
        kind, P = make(rng)
        ref, refp = T1.brute_original(P)
        Q, _ = drop_mirror_components(P)
        K = compress_strand(Q, certify=ablation != 'no_cert', size_aware=SIZE_AWARE)
        K = Compressed.from_json(json.loads(json.dumps(K.to_json())))
        via = {e['id']: e['via'] for e in K.edges}
        if ablation == 'no_kappa': K.pairs = {k: 0.0 for k in K.pairs}
        if ablation == 'no_cross': K.pairs = {k: (0.0 if via[k[0]] != via[k[1]] else x) for k, x in K.pairs.items()}
        if ablation == 'no_virtual':
            virt = {v for v, d in K.nodes.items() if d['kind'] != 'orig'}
            K.edges = [e for e in K.edges if e['u'] not in virt and e['v'] not in virt]
            for v in virt: K.nodes.pop(v)
        if solver == 'brute': val, sol = solve_bruteforce(K)
        else: val, sol, _ = solve_milp(K)
        ok = (val == ref) or (val != NEG and ref != NEG and abs(val - ref) < 1e-6)
        path = None
        if sol is not None:
            try:
                path = restore(K, sol); pv, why = P.value(path)
            except AssertionError as ex:                     # only reachable with an ablation
                pv, why = NEG, 'restore failed: %s' % ex
            ok = ok and why == 'ok' and abs(pv - val) < 1e-6
            used = set(sol['edges'])
            if K.nodes[sol['start']]['kind'] != 'orig' or any(K.nodes[e['v']]['kind'] != 'orig' for e in K.edges if e['id'] in used):
                agg['used_virtual'] += 1
            up = [(a, b) for (a, b), k in K.pairs.items() if a in used and b in used and k < 0]
            agg['used_correction'] += bool(up); agg['used_cross_correction'] += any(via[a] != via[b] for a, b in up)
        if not ok:
            fails += 1
            if fails <= 5: print('FAIL', it, kind, 'ref', ref, refp, 'got', val, path)
        st = K.stats
        agg['instances'] += 1; agg['symmetric'] += st['symmetric_vertices'] > 0
        agg['with_hidden'] += st['hidden'] > 0; agg['hidden'] += st['hidden']
        agg['vertices'] += st['original_vertices']; agg['compressed_nodes'] += st['nodes']
        agg['components'] += st['hidden_components']; agg['two_face_reads'] += st['reads_with_both_faces']
        agg['corrections'] += st['pair_corrections']; agg['forbidden'] += st['forbidden_pairs']
        agg['cross_pairs'] += st['pairs_between_mirror_components']
        agg['virtual'] += st['virtual_start'] + st['virtual_end']
    agg.update(failures=fails, ablation=ablation, seed=seed, solver=solver, seconds=round(time.time() - t0, 1))
    print(json.dumps(agg))
    return fails


if __name__ == '__main__':
    if 'big' in sys.argv[5:]: BIG = True
    if 'size_aware' in sys.argv[5:]: SIZE_AWARE = True
    if 'selfcheck' in sys.argv[5:]:
        import mimo_strand; mimo_strand.SELF_CHECK = True
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, int(sys.argv[2]) if len(sys.argv) > 2 else 1,
        sys.argv[3] if len(sys.argv) > 3 else 'none', sys.argv[4] if len(sys.argv) > 4 else 'brute')
