"""Reference-free solve on one island of the CHM13 region, then a sequence-level check: spell the contig from the reads of the
layout and align it to the reference region (mappy asm5, eqx).  Control: the best reference-consistent layout spelled the same way.
usage: island_solve.py graph.json aln.pkl truth.paf R7DIR TL reads.fastq reference.fa island_index out.json"""
import sys, os, json, math, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common, objlib, mappy
flip = common.flip
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], 0.9)
R7 = sys.argv[4]; TL = int(sys.argv[5]); FQ, REF, II, OUT = sys.argv[6], sys.argv[7], int(sys.argv[8]), sys.argv[9]
R, keys, L = d.records, d.keys, d.L
OFF = 1065221
D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
e2, dmix, share = objlib.estimate(D, M); eps = e2 / 2; delta = 3 * e2; GAMMA = 0.05
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2); b1 = math.log(1 + delta / (2 * eps))
def weights(voted):
    def b(n, m): return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap) if voted else b1
    Wk = {k: a_ * R[k]['M'] - sum(b(n, m) for n, m in R[k]['nm']) for k in keys}
    beta = float(np.median([Wk[k] / R[k]['o'] for k in keys])) * (1 - GAMMA)
    return beta, {k: Wk[k] - beta * R[k]['o'] for k in keys}
V = sorted([v for v in d.nodes if d.travel(v) is not None and d.travel(v)[0] == 1], key=lambda v: d.travel(v)[1])
pos = {v: d.travel(v)[1] for v in V}; end = {v: pos[v] + L[v[:-1]] for v in V}
isl = [i for i in json.load(open(os.path.dirname(sys.argv[2]) + '/islands.json'))['islands'] if i[2] > 5]
s0, e0, n0 = isl[II]
reads = {v[:-1] for v in V if s0 - 1 <= pos[v] and end[v] <= e0 + 1}
sub = {uv: k for uv, k in d.arcs.items() if uv[0][:-1] in reads and uv[1][:-1] in reads}
print('island complex144 %.0f-%.0f kb: %d reads, %d arcs (%d reference-consistent)' % ((s0 - OFF) / 1e3, (e0 - OFF) / 1e3, len(reads), len(sub), sum(1 for uv in sub if d.arc_true[uv])), flush=True)
seqs = {n: s for n, s, _ in mappy.fastx_read(FQ) if n in reads}
ref = {n: s for n, s, _ in mappy.fastx_read(REF)}
aln = mappy.Aligner(REF, preset='asm5', best_n=10, extra_flags=0x4000000)
cg = re.compile(r'(\d+)([=XID])')
def oriented(v): return seqs[v[:-1]] if v[-1] == '+' else mappy.revcomp(seqs[v[:-1]])
def spell(P):
    s = [oriented(P[0])]
    for u, v in zip(P, P[1:]):
        r = R[d.arcs[(u, v)]]; iv = r['tiv'] if r['t'] == v[:-1] else r['qiv']; lv = len(seqs[v[:-1]])
        ev = iv[1] if v[-1] == '+' else lv - iv[0]
        s.append(oriented(v)[ev:])
    return ''.join(s)
def check(name, P):
    c = spell(P); hits = sorted([h for h in aln.map(c) if h.q_en - h.q_st >= 3000], key=lambda h: -(h.q_en - h.q_st))
    print('  %s: contig %d bp from %d reads' % (name, len(c), len(P)))
    out = []
    for h in hits[:6]:
        x = sum(int(n) for n, op in cg.findall(h.cigar_str) if op == 'X')
        i1 = sum(1 for n, op in cg.findall(h.cigar_str) if op in 'ID' and int(n) == 1)
        i2 = [int(n) for n, op in cg.findall(h.cigar_str) if op in 'ID' and int(n) >= 2]
        print('    contig %d-%d (%.1f%%) on reference %d-%d (complex144 %.1f-%.1f kb) strand %+d primary=%s: substitutions %d, 1-bp indels %d, longer indels %d (total %d bp, largest %d)' % (
            h.q_st, h.q_en, 100.0 * (h.q_en - h.q_st) / len(c), h.r_st, h.r_en, (h.r_st - OFF) / 1e3, (h.r_en - OFF) / 1e3, h.strand, h.is_primary, x, i1, len(i2), sum(i2), max(i2) if i2 else 0))
        out.append(dict(q=(h.q_st, h.q_en), r=(h.r_st, h.r_en), strand=h.strand, primary=bool(h.is_primary), X=x, indel1=i1, indel2=len(i2), indel2bp=sum(i2)))
    return dict(length=len(c), hits=out)
def island_dp(Vi, beta, Sk):
    Pre = {}; prev = {}
    for v in Vi:
        b, p = 0.0, None
        for u, k in d.in_adj[v]:
            if u in Pre and d.arc_true[(u, v)] and Pre[u] + Sk[k] > b: b, p = Pre[u] + Sk[k], u
        Pre[v] = b + beta * L[v[:-1]]; prev[v] = p
    e = max(Pre, key=Pre.get); P = [e]
    while prev[P[-1]] is not None: P.append(prev[P[-1]])
    return Pre[e], P[::-1]
sys.path.insert(0, R7)
import networkx as nx
from bidirected import BiProblem
from bi_pipeline import run_bi
res = {}
for voted in (False, True):
    tag = 'voted' if voted else 'unvoted'
    beta, Sk = weights(voted); sc = 1000.0 / (beta * 17241)
    Vi = [v for v in V if v[:-1] in reads]; Ft, Pt = island_dp(Vi, beta, Sk)
    G = nx.DiGraph(); G.add_nodes_from([r + s for r in reads for s in '+-']); G.add_edges_from(sub)
    BP = BiProblem.from_digraph(G, {uv: Sk[k] * sc for uv, k in sub.items()}, {r: beta * L[r] * sc for r in reads})
    t1 = time.time(); r = run_bi(BP, 'cpsat', TL, sigma={}, use_reach=False); el = time.time() - t1; P = r['path']
    print('%s: reference-consistent layout %d reads, F = %.1f' % (tag, len(Pt), Ft))
    res[tag] = dict(ref_path=Pt, ref_F=Ft, ref_check=check('reference-consistent layout', Pt))
    if P is None: print('  CP-SAT found no layout in %.0fs' % el, flush=True); continue
    ok = sum(1 for u, v in zip(P, P[1:]) if d.arc_true[(u, v)])
    print('  CP-SAT %.0fs proven=%s: %d reads, joins consistent with reference positions %d of %d, F - F(reference-consistent) = %+.1f' % (el, r['status'].get('optimal'), len(P), ok, len(P) - 1, r['value'] / sc - Ft))
    res[tag].update(path=P, F=r['value'] / sc, seconds=el, proven=bool(r['status'].get('optimal')), joins_ok=ok, check=check('solved layout', P))
    json.dump(res, open(OUT, 'w')); sys.stdout.flush()
