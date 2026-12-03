# equivalence test: mask versions of conflicts / certified against the pair-by-pair reference versions
import sys, random, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import bidirected as B
import test_random_bi as T
rng = random.Random(int(sys.argv[2])); n = 0; bad = 0; nb = 0; cert = 0; t0 = time.time(); N = int(sys.argv[1])
while n < N:
    T.BIG = (n % 3 == 0)
    kind, BP = T.make(rng); n += 1
    for use_reach in (True, False):
        reaches = B.reachability(BP) if use_reach else None
        sg = B.choose_greedy(BP)
        drop = [r for r in sorted(sg) if rng.random() < 0.15]        # also blocks of other shapes
        for sgx in (sg, {r: s for r, s in sg.items() if r not in drop}):
            for ma in (True, False):
                P, X, comps = B._blocks(BP, sgx, ma, reaches)
                for K in comps:
                    nb += 1
                    a = K.conflicts(); b = K.conflicts_reference()
                    ok = (list(a) == list(b)) and all(a[s] == b[s] for s in a)
                    c1 = K.certified(); c2 = K.certified_reference(); cert += c1
                    if not ok or c1 != c2: bad += 1
print('instances', n, 'blocks compared', nb, 'certified', cert, 'not certified', nb - cert, 'differences', bad, 'sec', round(time.time() - t0, 1))
