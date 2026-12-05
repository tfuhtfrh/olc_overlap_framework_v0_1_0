"""Overlap graph of the CHM13 chr2 region reads, built exactly like graph "C2" of the cleaned yeast run.

    python build_graph.py <read_cleaning_foldback dir> <reads .fa (after the support rule T2)> <all-vs-all PAF of these reads>
                          <out .graphml> <out .json> [gc_min=0.27] [contained=1] [min_len=1000] [ctol=1000]
                          [imin=0.92] [smin=1000] [slop=1000] [contained_paf=<PAF>]

The steps and their defaults are those of mimo/cbs1190_cleaned/build_graphs.py (branch claude/project-thread-eycdvf), which
uses cleanlib of the read-cleaning notes (branch claude/project-thread-ktjdd8); nothing is retuned for this data set:
  1. reads with GC < gc_min are set aside (the yeast rule for mitochondrial-like reads; here it is expected to select nothing),
  2. reads >= min_len; a read is contained when an overlap with a longer read leaves at most ctol uncovered at each of its
     ends (identity >= 0.92, as in cleanlib); contained reads do not enter the layout graph,
  3. arcs: dovetail overlaps with identity >= imin, length >= smin, end tolerance slop,
  4. only weak components with >= 5 reads are written (node attribute `length`).
contained=0 skips step 2 (comparison only).  contained_paf: take the overlaps for step 2 from another PAF (for
example the same overlaps restricted to identity >= 0.99) while the arcs of step 3 come from the main PAF.
The .json holds numbers only.
"""
import sys, json
import networkx as nx
LIB, FA, PAF, OUT, OUTJ = sys.argv[1:6]
sys.path.insert(0, LIB)
from cleanlib import Overlaps                                   # noqa: E402
o = dict(gc_min='0.27', contained='1', min_len='1000', ctol='1000', imin='0.92', smin='1000', slop='1000', contained_paf='')
o.update(a.split('=', 1) for a in sys.argv[6:])
MIN_READS = 5


def read_fa(path):
    L = {}; gc = {}; name = None
    for line in open(path):
        if line[0] == '>': name = line[1:].strip().split()[0]
        else:
            s = line.strip(); L[name] = len(s); gc[name] = (s.count('G') + s.count('C')) / max(1, len(s))
    return L, gc


L, gc = read_fa(FA)
ov = Overlaps(PAF)
low_gc = {r for r in L if gc[r] < float(o['gc_min'])}
short = {r for r in L if L[r] < int(o['min_len'])} - low_gc
st = set(L) - low_gc - short
ovc = Overlaps(o['contained_paf']) if o['contained_paf'] else ov
cont = ovc.contained(st, int(o['ctol'])) if o['contained'] == '1' else set()
alive = st - cont
G = ov.build(alive, int(o['smin']), float(o['imin']), int(o['slop']))
blocks = []; seen = set()
for C in nx.weakly_connected_components(G):
    reads = frozenset(x[:-1] for x in C)
    if len(reads) < MIN_READS or reads in seen: continue
    seen.add(reads); blocks.append((C, reads, len(reads) * 2 == len(C)))
blocks.sort(key=lambda t: -len(t[1]))
keep = set()
for C, reads, glued in blocks: keep |= set(C) | {x[:-1] + ('-' if x[-1] == '+' else '+') for x in C}
H = G.subgraph(sorted(keep)).copy()
for v in H: H.nodes[v]['length'] = int(L[v[:-1]])
nx.write_graphml(H, OUT)
no_arc = sum(1 for r in alive if G.degree(r + '+') == 0 and G.degree(r + '-') == 0)
o['contained_paf'] = o['contained_paf'].split('/')[-1]
info = dict(options=o, reads=len(L), bases=sum(L.values()), low_gc_set_aside=len(low_gc), shorter_than_min_len=len(short),
            contained=len(cont), bases_contained=sum(L[r] for r in cont), kept=len(alive), bases_kept=sum(L[r] for r in alive),
            kept_without_any_arc=no_arc, arcs=G.number_of_edges(),
            blocks=len(blocks), blocks_with_both_strands=sum(1 for b in blocks if b[2]),
            reads_per_block=[len(b[1]) for b in blocks], both_strands_per_block=[bool(b[2]) for b in blocks],
            reads_in_blocks=sum(len(b[1]) for b in blocks), bases_in_blocks=sum(L[r] for b in blocks for r in b[1]),
            vertices_written=H.number_of_nodes(), arcs_written=H.number_of_edges())
json.dump(info, open(OUTJ, 'w'), indent=1); print(json.dumps(info))
