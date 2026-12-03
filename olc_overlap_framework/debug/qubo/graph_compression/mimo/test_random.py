"""Random small graphs: compressed pipeline vs brute force on the original graph.

    python test_random.py [N=1000] [seed=1] [ablation] [brute|milp] [big]

ablation: none | no_kappa (drop pair corrections) | no_virtual (drop virtual start/end vertices)
          | no_cert (accept every hidden component)
With an ablation the run is expected to show failures; that is the point (the tests can see the omission).
"""
import json
import random
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mimo_compress as MC                                           # noqa: E402
from mimo_compress import NEG, Problem, Compressed, compress        # noqa: E402
from mimo_solve import solve_bruteforce, solve_milp, restore        # noqa: E402
from pipeline import drop_mirror_components                          # noqa: E402


def brute_original(P):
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


# ---- generators ----
def gen_dna(rng, rc=False):
    """reads from a random genome with planted repeats; edges = exact suffix-prefix overlaps."""
    L = rng.randint(250, 450)
    g = [rng.choice('ACGT') for _ in range(L)]
    for _ in range(rng.randint(1, 3)):
        R = rng.randint(25, 70); s = rng.randint(0, L - R); t = rng.randint(0, L - R)
        g[t:t + R] = g[s:s + R]
    g = ''.join(g)
    n = rng.randint(7, 14) if not rc else rng.randint(5, 8)
    reads = []
    for i in range(n):
        ln = rng.randint(50, 110); s = rng.randint(0, L - ln); reads.append(g[s:s + ln])
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    rcs = lambda x: ''.join(comp[ch] for ch in reversed(x))
    nodes = {}
    for i, r in enumerate(reads):
        nodes['%d+' % i] = r
        if rc: nodes['%d-' % i] = rcs(r)
    G = nx.DiGraph(); G.add_nodes_from(nodes)
    for u, ru in nodes.items():
        for v, rv in nodes.items():
            if u[:-1] == v[:-1]: continue
            for k in range(min(len(ru), len(rv)) - 1, 11, -1):
                if ru[-k:] == rv[:k]: G.add_edge(u, v, ov=k); break
    flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
    w = {}; salt = rng.random()
    for a, b, d in G.edges(data=True):          # mirror edges get the same weight, as in real data
        key = min((a, b), (flip(b), flip(a)))
        w[(a, b)] = d['ov'] + random.Random(hash((salt, key))).randint(-15, 5)
    return G, w, {v: v[:-1] for v in G}


def gen_random(rng):
    n = rng.randint(6, 14)
    G = nx.DiGraph(); G.add_nodes_from(str(i) for i in range(n))
    perm = [str(i) for i in range(n)]; rng.shuffle(perm)
    for a, b in zip(perm, perm[1:]):
        if rng.random() < 0.9: G.add_edge(a, b)
    for _ in range(rng.randint(0, 2 * n)):
        a, b = rng.sample(perm, 2); G.add_edge(a, b)
    w = {(a, b): rng.randint(-6, 20) for a, b in G.edges()}
    phys = {v: v for v in G}
    if rng.random() < 0.25:
        for _ in range(rng.randint(1, 2)):
            a, b = rng.sample(perm, 2); phys[b] = phys[a]
    return G, w, phys


def gen_struct(rng):
    """overlap-like: local windows (span-1/2 edges, small bubbles) joined by a few long-range repeat edges."""
    k = rng.randint(2, 4); G = nx.DiGraph(); segs = []; nid = 0
    for _ in range(k):
        L = rng.randint(3, 8); seg = [str(i) for i in range(nid, nid + L)]; nid += L; segs.append(seg)
        G.add_nodes_from(seg)
        for a, b in zip(seg, seg[1:]): G.add_edge(a, b)
        for i in range(L - 2):
            if rng.random() < 0.35: G.add_edge(seg[i], seg[i + 2])
        if rng.random() < 0.15 and L >= 3:
            i = rng.randint(1, L - 2); G.add_edge(seg[i], seg[i - 1])
    allv = [str(i) for i in range(nid)]
    for a, b in zip(segs, segs[1:]):
        if rng.random() < 0.8: G.add_edge(a[-1], b[0])
    for _ in range(rng.randint(1, 4)):
        a, b = rng.sample(allv, 2); G.add_edge(a, b)
    w = {(a, b): rng.randint(-8, 25) for a, b in G.edges()}
    return G, w, {v: v for v in G}


def gen_dag_cross(rng):
    """two or three parallel chains with cross links and a couple of back edges: makes hidden components
    with several entries and exits, which is what the pair corrections are for."""
    k = rng.randint(2, 3); G = nx.DiGraph(); chains = []; nid = 0
    for _ in range(k):
        L = rng.randint(3, 6); ch = [str(i) for i in range(nid, nid + L)]; nid += L; chains.append(ch)
        G.add_nodes_from(ch)
        for a, b in zip(ch, ch[1:]): G.add_edge(a, b)
    for _ in range(rng.randint(2, 6)):
        a, b = rng.sample(range(k), 2)
        i = rng.randrange(len(chains[a])); j = rng.randrange(len(chains[b]))
        if i <= j: G.add_edge(chains[a][i], chains[b][j])
    allv = [v for ch in chains for v in ch]
    for _ in range(rng.randint(1, 3)):
        a, b = rng.sample(allv, 2); G.add_edge(a, b)
    w = {(a, b): rng.randint(-8, 25) for a, b in G.edges()}
    return G, w, {v: v for v in G}


def gen_big(rng):
    """larger overlap-like graph (about 16-22 vertices): a long backbone with skips, bubbles, a few repeat
    edges forward and backward.  Still small enough for brute force because it is sparse."""
    n = rng.randint(16, 22); V = [str(i) for i in range(n)]; G = nx.DiGraph(); G.add_nodes_from(V)
    for i in range(n - 1):
        if rng.random() < 0.93: G.add_edge(V[i], V[i + 1])
        if i + 2 < n and rng.random() < 0.25: G.add_edge(V[i], V[i + 2])
    for _ in range(rng.randint(2, 5)):
        a, b = rng.sample(range(n), 2); G.add_edge(V[a], V[b])
    w = {(a, b): rng.randint(-8, 25) for a, b in G.edges()}
    return G, w, {v: v for v in G}


BIG = False


def make(rng):
    kind = 'big' if BIG else rng.choice(['dna', 'dna_rc', 'rand', 'struct', 'struct', 'cross', 'cross'])
    G, w, phys = {'dna': gen_dna, 'dna_rc': lambda r: gen_dna(r, True), 'rand': gen_random,
                  'struct': gen_struct, 'cross': gen_dag_cross, 'big': gen_big}[kind](rng)
    lam = rng.choice([0, 0, 1, 5, 30, 1000])
    c = {v: lam + (rng.randint(-3, 3) if rng.random() < 0.3 else 0) for v in G}
    start = end = None
    r = rng.random(); V = sorted(G)
    if r < 0.12: start = rng.choice(V)
    elif r < 0.24: end = rng.choice(V)
    elif r < 0.32: start, end = rng.sample(V, 2)
    return kind, Problem(G, w, c, phys, start, end)


def run(N=1000, seed=1, ablation='none', solver='brute'):
    rng = random.Random(seed); t0 = time.time()
    orig_cert = MC.Component.certified
    if ablation == 'no_cert': MC.Component.certified = lambda self, max_slots=2500: True
    fails = 0; agg = dict(instances=0, with_hidden=0, hidden=0, vertices=0, compressed_nodes=0, components=0,
                          corrections=0, forbidden=0, virtual=0, used_virtual=0, used_correction=0)
    try:
        for it in range(N):
            kind, P = make(rng)
            ref, refp = brute_original(P)
            Q, _ = drop_mirror_components(P)
            K = compress(Q)
            K = Compressed.from_json(json.loads(json.dumps(K.to_json())))
            if ablation == 'no_kappa': K.pairs = {k: 0.0 for k in K.pairs}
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
                if any(a in used and b in used and k < 0 for (a, b), k in K.pairs.items()): agg['used_correction'] += 1
            if not ok:
                fails += 1
                if fails <= 5: print('FAIL', it, kind, 'ref', ref, refp, 'got', val, path)
            st = K.stats
            agg['instances'] += 1; agg['with_hidden'] += st['hidden'] > 0; agg['hidden'] += st['hidden']
            agg['vertices'] += st['original_vertices'] if not Q is P else len(P.G)
            agg['compressed_nodes'] += st['nodes']; agg['components'] += st['hidden_components']
            agg['corrections'] += st['pair_corrections']; agg['forbidden'] += st['forbidden_pairs']
            agg['virtual'] += st['virtual_start'] + st['virtual_end']
    finally:
        MC.Component.certified = orig_cert
    agg.update(failures=fails, ablation=ablation, seed=seed, solver=solver, seconds=round(time.time() - t0, 1))
    print(json.dumps(agg))
    return fails


if __name__ == '__main__':
    if len(sys.argv) > 5 and sys.argv[5] == 'big': BIG = True
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, int(sys.argv[2]) if len(sys.argv) > 2 else 1,
        sys.argv[3] if len(sys.argv) > 3 else 'none', sys.argv[4] if len(sys.argv) > 4 else 'brute')
