"""Step 22: the single support rule (s21) against the special-case pipeline (s11-s13), side by side.

    python -I s22_compare_pipelines.py <scratch_dir> [labels...]

Every read set is rebuilt into a graph on the collaborator's terms (reads of the collaborator graph, parts of a cut
read count as that read; overlap >= 1 kb, identity >= 0.92, end tolerance 1000 bp) and measured the same way:
  dual pairs, pairs that disagree in direction (s17), strand-coupled reads (s14),
  the same with the mitochondrial-like pieces (GC < 0.27, per piece) set aside first,
  blocks after contained reads are recomputed (s19), reads that still fold back on themselves,
  and how many of the 162 reads with a real inverted structure still hold that structure in one piece.
"""
import sys, os, json, collections, csv
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
S = sys.argv[1]; only = set(sys.argv[2:])
base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
T1 = json.load(open('out/s11_turn_support.json'))['fold']
real = {r: f for r, f in T1.items() if f['class'] != 'artefact_cut'}
def read_fa(path):
    L = {}; G = {}
    for line in open(path):
        if line[0] == '>': name = line[1:].strip()
        else: s = line.strip(); L[name] = len(s); G[name] = (s.count('G') + s.count('C')) / max(1, len(s))
    return L, G
def flags_pieces(d):                      # special-case pipeline: is the real structure of a read still in one piece?
    cut = collections.defaultdict(list)
    for k in (1, 2):
        for row in csv.DictReader(open('%s/flags_round%d.tsv' % (d, k)), delimiter='\t'):
            if row['action'] == 'split_at_junction': cut[row['read']] += [int(x) for x in row['position'].split(',')]
            if row['action'] == 'cut_at_turn': cut[row['read']].append(int(row['position']))
    return sum(1 for r, f in real.items() if not any(f['lo'] <= p <= f['hi'] for p in cut.get(r, [])))
def table_pieces(path):
    pc = collections.defaultdict(list)
    for row in csv.DictReader(open(path), delimiter='\t'): pc[row['read']].append((int(row['from']), int(row['to'])))
    return sum(1 for r, f in real.items() if r not in pc or any(a <= f['lo'] and e >= f['hi'] for a, e in pc[r]))
SETS = [('A0  original reads', None, S + '/work/ava.paf', lambda: len(real)),
        ('P2  special cases: cut at the symmetry centre + split joins', S + '/r2/reads_r2.fa', S + '/r2/ava_r2.paf', lambda: flags_pieces(os.path.join(DATA, 'cut_and_flag_v2'))),
        ('P3  special cases: cut at the switch point + split joins', S + '/v3/r2/reads_r2.fa', S + '/v3/r2/ava_r2.paf', lambda: flags_pieces(S + '/v3/flags')),
        ('T1k1  one rule: cut where no other read runs through', S + '/trim/reads_T1k1.fa', S + '/trim/ava_T1k1.paf', lambda: table_pieces(S + '/trim/pieces_T1k1.tsv')),
        ('T1k2  one rule, at least 2 reads must run through', S + '/trim/reads_T1k2.fa', S + '/trim/ava_T1k2.paf', lambda: table_pieces(S + '/trim/pieces_T1k2.tsv')),
        ('T2  one rule, cut only where reads on both sides stop and go on (a join)', S + '/trim/reads_T2.fa', S + '/trim/ava_T2.paf', lambda: table_pieces(S + '/trim/pieces_T2.tsv')),
        ('TD  one rule, relative to the local depth (half)', S + '/trim/reads_TD.fa', S + '/trim/ava_TD.paf', lambda: table_pieces(S + '/trim/pieces_TD.tsv')),
        ('T3  one rule, cut only where a read on either side stops and goes on', S + '/trim/reads_T3.fa', S + '/trim/ava_T3.paf', lambda: table_pieces(S + '/trim/pieces_T3.tsv')),
        ('TD3  relative to the local depth, cut only where a read on either side stops and goes on', S + '/trim/reads_TD3.fa', S + '/trim/ava_TD3.paf', lambda: table_pieces(S + '/trim/pieces_TD3.tsv'))]
def coupled(G):
    n = 0
    for C in nx.strongly_connected_components(G):
        if len(C) > 1: n += sum(1 for x in C if x[-1] == '+' and x[:-1] + '-' in C)
    return n
def measure(G):
    P, sig, bad = orientation_assign(G)
    return dict(reads_with_overlaps=len({r for p in P for r in p}), adjacent_pairs=len(P), dual_pairs=sum(1 for v in P.values() if v[0] and v[1]),
                disagreeing_pairs=len(bad), strand_coupled_reads=coupled(G))
def blocks(G, L):
    gl = []; cl = []; seen = set()
    for C in nx.weakly_connected_components(G):
        reads = frozenset(x[:-1] for x in C)
        if len(reads) < 5 or reads in seen: continue
        seen.add(reads); (gl if len(reads) * 2 == len(C) else cl).append((len(reads), sum(L[r] for r in reads)))
    return dict(glued=len(gl), clean=len(cl), glued_reads=sum(n for n, b in gl), glued_Mb=round(sum(b for n, b in gl) / 1e6, 2),
                clean_reads=sum(n for n, b in cl), clean_Mb=round(sum(b for n, b in cl) / 1e6, 2), largest_glued=max([n for n, b in gl] or [0]))
res = []
for label, fa, paf, intact in SETS:
    if label.split()[0] not in (only or {'A0', 'P2', 'P3', 'T1k1', 'T1k2', 'T2', 'TD'}): continue
    if fa is None:
        seqs = {r: s for r, s in load_reads().items() if len(s) >= 500}
        L = {r: len(s) for r, s in seqs.items()}; gc = {r: (s.count('G') + s.count('C')) / len(s) for r, s in seqs.items()}; del seqs
    else: L, gc = read_fa(fa)
    ov = Overlaps(paf); fb, _ = find_foldback(paf); fb = {r for r, f in fb.items() if f['kind'] == 'foldback'}
    alive = {r for r in L if base(r) in graph_reads}; nuc = {r for r in alive if gc[r] >= 0.27}
    row = dict(label=label, pieces=len(L), bases=sum(L.values()), real_structures_in_one_piece=intact(), still_fold_back=len(fb & alive), still_fold_back_not_AT_rich=len(fb & nuc))
    row['all'] = measure(ov.build(alive)); Gn = ov.build(nuc); row['not_AT_rich'] = measure(Gn)
    Pn = collections.defaultdict(set)
    for u, v in Gn.edges(): Pn[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
    cause = collections.Counter('a read with a real inverted structure' if any(base(r) in real for r in p) else 'a read that still folds back' if any(r in fb for r in p) else 'neither'
                                for p, o in Pn.items() if len(o) == 2 and len(p) == 2)
    row['not_AT_rich_dual_pairs_by_cause'] = dict(cause)
    for key, st in (('recontained_all', {r for r in L if L[r] >= 1000}), ('recontained_not_AT_rich', {r for r in L if L[r] >= 1000 and gc[r] >= 0.27})):
        st = st - ov.contained(st, 1000); G = ov.build(st); row[key] = dict(blocks(G, L), **measure(G))
    res.append(row); del ov
    print('\n== %s\n   pieces %d, %.1f Mb | real structures still in one piece %d of %d | reads that still fold back: %d (not AT-rich %d)' % (
        label, row['pieces'], row['bases'] / 1e6, row['real_structures_in_one_piece'], len(real), row['still_fold_back'], row['still_fold_back_not_AT_rich']))
    for key, name in (('all', 'collaborator read set'), ('not_AT_rich', '  ... mitochondrial-like pieces set aside')):
        print('   %-42s reads with overlaps %(reads_with_overlaps)5d | adjacent pairs %(adjacent_pairs)6d | dual pairs %(dual_pairs)5d | disagreeing pairs %(disagreeing_pairs)5d | strand-coupled reads %(strand_coupled_reads)5d' % dict(row[key], **{}) % () if False else
              '   %-42s reads with overlaps %5d | adjacent pairs %6d | dual pairs %5d | disagreeing pairs %5d | strand-coupled reads %5d' % (
                  name, row[key]['reads_with_overlaps'], row[key]['adjacent_pairs'], row[key]['dual_pairs'], row[key]['disagreeing_pairs'], row[key]['strand_coupled_reads']))
    print('     dual pairs among the not AT-rich pieces, by what is in the pair:', row['not_AT_rich_dual_pairs_by_cause'])
    for key, name in (('recontained_all', 'contained reads recomputed'), ('recontained_not_AT_rich', '  ... mitochondrial-like pieces set aside')):
        b = row[key]
        print('   %-42s glued blocks %d (%d reads, %.1f Mb; largest %d reads) | clean blocks %d (%d reads, %.1f Mb) | dual pairs %d | disagreeing pairs %d' % (
            name, b['glued'], b['glued_reads'], b['glued_Mb'], b['largest_glued'], b['clean'], b['clean_reads'], b['clean_Mb'], b['dual_pairs'], b['disagreeing_pairs']), flush=True)
json.dump(res, open('out/s22_compare_pipelines%s.json' % ('_' + '_'.join(sorted(only)) if only else ''), 'w'), indent=1)
