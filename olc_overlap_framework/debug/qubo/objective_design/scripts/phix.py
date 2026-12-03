"""phiX174 datasets under the proposed objective (read-only experiment).
usage: phix.py R7DIR MODE DATASET_DIR [time_limit]"""
import sys, os, re, gzip, json, math, time, collections
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, networkx as nx, mappy
from bidirected import BiProblem
from bi_pipeline import run_bi
import objlib
MODE, DIR = sys.argv[2], sys.argv[3]; TL = int(sys.argv[4]) if len(sys.argv) > 4 else 300
GEN = 5386
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
cg = re.compile(r'(\d+)([=XID])')
def paf_sites(f):
    qs, qe, sd, ts = int(f[2]), int(f[3]), f[4], int(f[7])
    c = [x for x in f if x.startswith('cg:Z:')][0][5:]
    tp, qo = ts, 0; out = []; n1 = 0
    for n, op in cg.findall(c):
        n = int(n); qp = (qs + qo) if sd == '+' else (qe - 1 - qo)
        if op == 'X':
            for i in range(n): out.append(((qp + i) if sd == '+' else (qp - i), tp + i, 'X'))
        elif op in 'ID':
            if n >= 2: out.append((qp, tp, 'L'))
            else: n1 += 1
        if op in '=X': tp += n; qo += n
        elif op == 'I': qo += n
        else: tp += n
    return out, n1
def arcs_from_paf(f, slop):
    """miniasm-style classification: dovetail arcs only (internal matches and containments are skipped)."""
    q, l1, b1, e1, sd, t, l2, ts, te = f[0], int(f[1]), int(f[2]), int(f[3]), f[4], f[5], int(f[6]), int(f[7]), int(f[8])
    if q == t: return None
    b2, e2 = (ts, te) if sd == '+' else (l2 - te, l2 - ts)
    if min(b1, b2) + min(l1 - e1, l2 - e2) > slop: return None
    if (b1 <= b2 and l1 - e1 <= l2 - e2) or (b1 >= b2 and l1 - e1 >= l2 - e2): return None
    to = t + ('+' if sd == '+' else '-')
    return (q + '+', to) if b1 > b2 else (to, q + '+')
reads = {}; records = {}; arcs = {}   # arcs: (u,v) -> (record key, overlap)
if MODE in ('cycle12', 'cycle742'):
    if MODE == 'cycle12':
        fq, pafs, slop = 'SRR37543650.cycle12.scrubbed.forward_oriented.fastq.gz', ['reliable_overlaps.i0.96.o200.paf', 'all_vs_all.forward_oriented.paf'], 20
        keep = None
    else:
        fq, pafs, slop = 'SRR27862880.stride500.unique.fastq.gz', ['reliable_overlaps.i0.995.o80.paf'], 10
        keep = {l.split('\t')[3] for l in open(DIR + '/truth_cycles.tsv') if not l.startswith('cycle_id')}
    reads = {n: s for n, s, _ in mappy.fastx_read(DIR + '/' + fq)}
    if keep: reads = {n: s for n, s in reads.items() if n in keep}
    rel = [l.rstrip('\n').split('\t') for l in open(DIR + '/' + pafs[0])]
    withcg = {}
    for p in pafs:
        for l in open(DIR + '/' + p):
            f = l.rstrip('\n').split('\t')
            if any(x.startswith('cg:Z:') for x in f): withcg[tuple(f[:9])] = f
    for f in rel:
        if f[0] not in reads or f[5] not in reads: continue
        a = arcs_from_paf(f, slop)
        if a is None: continue
        g = withcg.get(tuple(f[:9]))
        if g is None: continue
        k = min(a, (flip(a[1]), flip(a[0])))
        if k in records and records[k]['M'] >= int(f[9]): continue
        sites, n1 = paf_sites(g)
        records[k] = dict(q=f[0], t=f[5], qiv=(int(f[2]), int(f[3])), tiv=(int(f[7]), int(f[8])), M=int(f[9]), sites=sites, n1=n1, o=max(int(f[3]) - int(f[2]), int(f[8]) - int(f[7])))
elif MODE == 'graph812':
    reads = {n: s for n, s, _ in mappy.fastx_read(DIR + '/reads.fastq.gz')}
    hdr = None
    for l in open(DIR + '/graph_edges.tsv'):
        f = l.rstrip('\n').split('\t')
        if hdr is None: hdr = f; continue
        d = dict(zip(hdr, f)); o = lambda x: '+' if int(x) > 0 else '-'
        a = (d['left_id'] + o(d['left_orientation']), d['right_id'] + o(d['right_orientation']))
        k = min(a, (flip(a[1]), flip(a[0])))
        records[k] = dict(q=d['left_id'], t=d['right_id'], qiv=(0, 0), tiv=(0, 0), M=int(d['matches']), sites=[(-1 - i, -1 - i, 'X') for i in range(int(d['edit_distance']))], n1=0, o=int(d['overlap_len']))
L = {r: float(len(s)) for r, s in reads.items()}
for k, a in records.items():
    arcs[k] = (k, a['o']); arcs[(flip(k[1]), flip(k[0]))] = (k, a['o'])
print('%s: reads %d (bases %d, depth %.1fx), bidirected edges %d' % (MODE, len(L), sum(L.values()), sum(L.values()) / GEN, len(records)))
# truth: map reads to the doubled reference
ref = next(s for n, s, _ in mappy.fastx_read([DIR + '/' + x for x in os.listdir(DIR) if x.endswith('.fasta') and 'x2' not in x][0]))
al = mappy.Aligner(seq=ref + ref, preset='sr' if MODE != 'cycle12' else 'map-ont')
truth = {}
for r, s in reads.items():
    hs = [h for h in al.map(s)]
    if hs:
        h = max(hs, key=lambda h: h.mlen); truth[r] = (h.r_st % GEN, h.strand, h.r_en - h.r_st)
print('reads mapped to reference: %d of %d' % (len(truth), len(L)))
def evaluate(P, tol):
    ok = 0; adv = 0.0
    for u, v in zip(P, P[1:]):
        o = arcs[(u, v)][1]; e = L[u[:-1]] - o; adv += e
        if u[:-1] not in truth or v[:-1] not in truth: continue
        du = truth[u[:-1]][1] * (1 if u[-1] == '+' else -1); dv = truth[v[:-1]][1] * (1 if v[-1] == '+' else -1)
        if du != dv: continue
        pu = truth[u[:-1]][0] if du == 1 else -(truth[u[:-1]][0] + truth[u[:-1]][2]); pv = truth[v[:-1]][0] if dv == 1 else -(truth[v[:-1]][0] + truth[v[:-1]][2])
        d = (pv - pu - e) % GEN
        ok += min(d, GEN - d) <= tol
    return ok, adv + L[P[-1][:-1]]
D = [len(a['sites']) for a in records.values()]; M = [a['M'] for a in records.values()]
print(objlib.poisson_mix_summary(D, M), '| edges with 0 differences: %d of %d' % (sum(1 for d in D if d == 0), len(D)))
e2, delta, share = objlib.estimate(D, M)
floor = 1.0 / sum(M)
if e2 < floor or delta < floor: print('rates below one difference in all aligned bases (%.2e): floored' % floor)
e2, delta = max(e2, floor), max(delta, floor)
print('mixture: 2eps = %.3e, delta = %.3e, low share %.2f' % (e2, delta, share))
if MODE != 'graph812': objlib.add_votes(records)
if os.environ.get('FINAL'):
    delta = 3 * e2; _eps = e2 / 2; _cap = math.log(1 / e2); a_ = math.log((1 - e2) / (1 - e2 - delta))
    def b(n, m, voted=True):
        if not voted: n, m = 2, 1
        return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * _eps ** m)), _cap)
    print('final parameters: delta = 3 x 2eps = %.3e, uniform split prior' % delta)
else: a_, b = objlib.make_b(e2, delta)
print('a = %.3e, b1 = %.3f, k = %.0f' % (a_, b(2, 1), b(2, 1) / a_))
G = nx.DiGraph(); G.add_nodes_from([r + s for r in L for s in '+-']); G.add_edges_from(arcs)
variants = [('unvoted', False, 0.0), ('unvoted', False, 0.05), ('voted', True, 0.0), ('voted', True, 0.05)] if MODE == 'cycle12' else [('unvoted', False, 0.0), ('unvoted', False, 0.05)]
for name, voted, gamma in variants:
    brule = 'median*(1-%.2f)' % gamma
    Wk = {k: a_ * r['M'] - sum(b(n, m, voted) for n, m in (r['nm'] if 'nm' in r else [(2, 1)] * len(r['sites']))) for k, r in records.items()}
    ratios = [Wk[k] / records[k]['o'] for k in records]
    beta = float(np.median(ratios)) * (1 - gamma)
    w = {(u, v): Wk[k] - beta * o for (u, v), (k, o) in arcs.items()}
    Sv = np.array(list(w.values()))
    sc = 1000.0 / (beta * float(np.median(list(L.values()))))      # CP-SAT rounds coefficients to 1e-3: rescale so that a median read is worth 1000
    BP = BiProblem.from_digraph(G, {e: x * sc for e, x in w.items()}, {r: beta * L[r] * sc for r in L})
    if os.environ.get('CHECK'):
        cyc = [l.split('\t')[2] for l in open(DIR + '/truth_cycles.tsv') if l.split('\t')[0] == '1']
        missing = [(u, v) for u, v in zip(cyc, cyc[1:] + cyc[:1]) if (u, v) not in arcs]
        if missing:
            i = cyc.index(missing[0][0]); cyc = cyc[i + 1:] + cyc[:i + 1]
        if len(missing) > 1: print('truth cycle has %d arcs that are not in this graph' % len(missing), missing[:3]); continue
        vt, why = BP.value(cyc); _, lt = evaluate(cyc, 30)
        print('[%s] truth cycle as a path: %d reads, missing arcs %d, F = %.4f (%s), layout length %d; sum of S over its edges %.5f; total read reward %.4f' % (brule, len(cyc), len(missing), vt / sc, why, lt, sum(w[e] for e in zip(cyc, cyc[1:])), beta * sum(L.values())))
        continue
    t0 = time.time(); r = run_bi(BP, 'cpsat', TL, sigma={}, use_reach=False); P = r['path']; el = time.time() - t0; r['value'] /= sc
    ok, ln = evaluate(P, 30 if MODE != 'cycle12' else 100)
    print('[%s, beta=%s %.3e] S: min %.3f median %.4f max %.3f | solved in %.0fs proven=%s: reads %d of %d, correct joins %d of %d, layout length %d (genome %d, %.2f laps), F=%.3f' % (
        name, brule, beta, Sv.min(), np.median(Sv), Sv.max(), el, r['status'].get('optimal'), len(P), len(L), ok, len(P) - 1, ln, GEN, ln / GEN, r['value']), flush=True)
