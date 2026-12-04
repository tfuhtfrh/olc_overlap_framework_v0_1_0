"""Where the reads go between the uncleaned graph and the cleaned one, and what the kept reads still cover (numbers only).

    python read_accounting.py <read_cleaning_foldback dir> <collaborator graph, all components .graphml> <original reads .fa>
                              <trimmed reads .fa> <all-vs-all PAF of the trimmed reads> <trimmed reads to reference PAF>
                              <original reads to reference PAF> <out .json>

Every trimmed piece is put into exactly one class, in the order the cleaned graph (C2 of build_graphs.py) is made:
  mitochondrial-like (GC < 0.27)  ->  shorter than 1 kb  ->  contained in another piece  ->  kept
and a kept piece is either in a block (weak component with >= 5 reads) or not.
"Contained" is the test of the cleaning library: another piece overlaps it over its whole length except at most 1 kb
at each end.  Such a piece adds no sequence of its own, which is checked here against the reference: for each class
the reference bases its alignments cover, and how many of them no kept piece covers.
The reference (nuclear chromosomes only) is used for this check alone.  Alignments shorter than 500 bp are ignored.
"""
import sys, json, collections
import numpy as np
import networkx as nx
LIB, GALL, FA0, FA1, PAF, TPAF1, TPAF0, OUT = sys.argv[1:9]
sys.path.insert(0, LIB)
from cleanlib import Overlaps                                   # noqa: E402
MIN_READS = 5; GC_MIN = 0.27; MITO = 'NC_001224.1'
base = lambda r: r.split('~')[0]


def read_fa(path):
    L = {}; gc = {}; name = None; buf = []
    def flush():
        if name is not None:
            s = ''.join(buf); L[name] = len(s); gc[name] = (s.count('G') + s.count('C')) / max(1, len(s))
    for line in open(path):
        if line[0] == '>': flush(); name = line[1:].strip().split()[0]; buf = []
        else: buf.append(line.strip())
    flush(); return L, gc


def alignments(path):
    """{read: [(contig, start, end)]} on the nuclear chromosomes, and the contig lengths"""
    out = collections.defaultdict(list); tl = {}
    for l in open(path):
        f = l.split('\t')
        if f[5] == MITO or int(f[8]) - int(f[7]) < 500: continue
        tl[f[5]] = int(f[6]); out[f[0]].append((f[5], int(f[7]), int(f[8])))
    return out, tl


def depth(reads, aln, tl):
    d = {c: np.zeros(n + 1, np.int32) for c, n in tl.items()}
    for r in reads:
        for c, s, e in aln.get(r, ()): d[c][s] += 1; d[c][e] -= 1
    return {c: np.cumsum(a[:-1]) for c, a in d.items()}


def chains(reads, aln):
    """Stretches of the reference over which the alignments of these reads follow each other with >= 1 kb of overlap:
    how many hold >= 5 alignments, the bases they span, and the length such that half of those bases are in stretches
    at least that long.  It only looks at reference positions, so it is what the reads could give at best."""
    per = collections.defaultdict(list)
    for r in reads:
        for c, s, e in aln.get(r, ()): per[c].append((s, e))
    spans = []
    for c, iv in per.items():
        iv.sort(); s0, e0 = iv[0]; n = 1
        for s, e in iv[1:]:
            if s <= e0 - 1000: e0 = max(e0, e); n += 1
            else:
                if n >= 5: spans.append(e0 - s0)
                s0, e0, n = s, e, 1
        if n >= 5: spans.append(e0 - s0)
    spans.sort(reverse=True); half = sum(spans) / 2; acc = 0; n50 = 0
    for x in spans:
        acc += x
        if acc >= half: n50 = x; break
    return dict(stretches=len(spans), bases=int(sum(spans)), half_in_stretches_of_at_least=int(n50))


covered = lambda d: int(sum(int((a > 0).sum()) for a in d.values()))
only = lambda d, e: int(sum(int(((d[c] > 0) & (e[c] == 0)).sum()) for c in d))      # covered by d and not by e
def summary(reads, L): return dict(reads=len(reads), bases=int(sum(L[r] for r in reads)))


L0, gc0 = read_fa(FA0); L1, gc1 = read_fa(FA1)
A = nx.read_graphml(GALL); graph_reads = {v[:-1] for v in A}
U = {v[:-1] for v in max(nx.weakly_connected_components(A), key=len)}
ov = Overlaps(PAF)
mito = {r for r in L1 if gc1[r] < GC_MIN}
short = {r for r in L1 if r not in mito and L1[r] < 1000}
st = set(L1) - mito - short
cont = ov.contained(st, 1000); kept = st - cont
G = ov.build(kept)
in_block = set(); comp_size = {}
for C in nx.weakly_connected_components(G):
    reads = {x[:-1] for x in C}
    for r in reads: comp_size[r] = len(reads)
    if len(reads) >= MIN_READS: in_block |= reads
kept_out = kept - in_block
alone = {r for r in kept_out if G.degree(r + '+') == 0 and G.degree(r + '-') == 0}

a1, tl = alignments(TPAF1); a0, _ = alignments(TPAF0)
nuclear = int(sum(tl.values()))
D = dict(all_pieces=depth(set(L1), a1, tl), nuclear_like=depth(set(L1) - mito, a1, tl), mito_like=depth(mito, a1, tl), short=depth(short, a1, tl),
         contained=depth(cont, a1, tl), kept=depth(kept, a1, tl), in_block=depth(in_block, a1, tl), kept_out=depth(kept_out, a1, tl),
         original=depth(set(L0), a0, tl), U=depth(U, a0, tl))
med = lambda d: float(np.median(np.concatenate(list(d.values()))))

# the reads of the uncleaned main component, one class each (the best class among a read's pieces)
pieces = collections.defaultdict(list)
for r in L1: pieces[base(r)].append(r)
rank = ['in a block of the cleaned graph', 'kept, not in a block', 'contained in another piece', 'shorter than 1 kb', 'mitochondrial-like', 'not among the trimmed pieces']
def cls(p):
    if p in in_block: return 0
    if p in kept: return 1
    if p in cont: return 2
    if p in short: return 3
    return 4
fate = collections.Counter(); fate_bases = collections.Counter()
for r in U:
    k = min((cls(p) for p in pieces.get(r, ())), default=5); fate[rank[k]] += 1; fate_bases[rank[k]] += L0[r]

res = dict(
    original_reads=summary(set(L0), L0), original_reads_shorter_than_500=sum(1 for r in L0 if L0[r] < 500),
    collaborator_graph=dict(reads=len(graph_reads), reads_without_any_overlap=sum(1 for r in graph_reads if A.degree(r + '+') == 0 and A.degree(r + '-') == 0),
                            main_component=summary(U, L0), main_component_mito_like=sum(1 for r in U if gc0[r] < GC_MIN)),
    trimmed_pieces=dict(all=summary(set(L1), L1), mito_like=summary(mito, L1), shorter_than_1kb=summary(short, L1), contained=summary(cont, L1),
                        kept=summary(kept, L1), kept_in_blocks=summary(in_block, L1), kept_not_in_blocks=summary(kept_out, L1),
                        kept_without_any_overlap=summary(alone, L1), kept_in_components_of_2_to_4=summary(kept_out - alone, L1),
                        median_length=dict(contained=float(np.median([L1[r] for r in cont])), kept=float(np.median([L1[r] for r in kept])),
                                           kept_in_blocks=float(np.median([L1[r] for r in in_block])), kept_not_in_blocks=float(np.median([L1[r] for r in kept_out])))),
    main_component_reads_end_up=dict(reads=dict(fate), bases=dict(fate_bases)),
    reference=dict(nuclear_bases=nuclear, covered={k: covered(d) for k, d in D.items()}, median_depth={k: med(d) for k, d in D.items()},
                   best_possible=dict(main_component=chains(U, a0), original_reads=chains(set(L0), a0), nuclear_like_pieces=chains(set(L1) - mito, a1),
                                      kept=chains(kept, a1), kept_in_blocks=chains(in_block, a1)),
                   covered_by_contained_but_by_no_kept_piece=only(D['contained'], D['kept']),
                   covered_by_short_but_by_no_kept_piece=only(D['short'], D['kept']),
                   covered_by_nuclear_like_pieces_but_by_no_kept_piece=only(D['nuclear_like'], D['kept']),
                   covered_by_main_component_but_by_no_kept_piece=only(D['U'], D['kept']),
                   covered_by_main_component_but_by_no_block_piece=only(D['U'], D['in_block']),
                   covered_by_kept_but_by_no_block_piece=only(D['kept'], D['in_block']),
                   covered_by_kept_but_not_by_main_component=only(D['kept'], D['U']),
                   covered_by_blocks_but_not_by_main_component=only(D['in_block'], D['U'])))
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))
