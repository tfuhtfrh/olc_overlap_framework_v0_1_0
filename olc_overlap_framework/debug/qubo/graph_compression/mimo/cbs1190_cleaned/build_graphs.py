"""Build the overlap graphs that are compared: before and after read cleaning.

    python build_graphs.py <read_cleaning_foldback dir> <collaborator graph, all components .graphml> <original reads .fa>
                           <trimmed reads .fa> <all-vs-all PAF of the trimmed reads> <out dir>
                           [orig_paf=<all-vs-all PAF of the original reads >= 500 bp>] [only=U2,...]

The cleaning itself is not done here.  It is the rule of the read-cleaning notes (branch claude/project-thread-ktjdd8,
read_cleaning_foldback/, variant T2): set the mitochondrial-like reads aside (GC < 0.27), then cut a read only where no
other read runs through AND reads on both sides stop there while they go on themselves; every piece is kept.
This script only turns read sets into graphs, with that folder's cleanlib (the collaborator's dovetail logic:
identity >= 0.92, overlap >= 1 kb, end tolerance 1 kb).

Graphs written (all weak components with >= MIN_READS reads; node attribute `length`):
  U    the collaborator's graph, largest component, as it was used before (mitochondrial-like reads included)
  Un   the collaborator's graph without the mitochondrial-like reads (not cleaned otherwise)
  C1   trimmed pieces of the collaborator's reads, mitochondrial-like pieces set aside
  C2   the same, contained pieces recomputed (pieces >= 1 kb, each end uncovered by <= 1 kb): the recommended preprocessing
  U2   (needs orig_paf) the original reads treated exactly like C2 except that nothing is cut: mitochondrial-like reads
       set aside, contained reads recomputed.  The fair "before" for C2.
"""
import sys, json, collections
import networkx as nx
LIB, GALL, FA0, FA1, PAF, OUT = sys.argv[1:7]
sys.path.insert(0, LIB)
from cleanlib import Overlaps                                   # noqa: E402
MIN_READS = 5; GC_MIN = 0.27
opt = dict(a.split('=', 1) for a in sys.argv[7:]); ONLY = set(opt['only'].split(',')) if 'only' in opt else None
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


def blocks(G):
    """weak components with >= MIN_READS reads, each mirror pair once: (vertices, reads, both strands inside?)"""
    out = []; seen = set()
    for C in nx.weakly_connected_components(G):
        reads = frozenset(x[:-1] for x in C)
        if len(reads) < MIN_READS or reads in seen: continue
        seen.add(reads); out.append((C, reads, len(reads) * 2 == len(C)))
    return sorted(out, key=lambda t: -len(t[1]))


def describe(name, make, L, note):
    if ONLY is not None and name not in ONLY: return None
    G = make(); bl = blocks(G); keep = set()
    for C, reads, glued in bl:
        keep |= set(C) | {x[:-1] + ('-' if x[-1] == '+' else '+') for x in C}
    H = G.subgraph(sorted(keep)).copy()
    for v in H: H.nodes[v]['length'] = int(L[v[:-1]])
    nx.write_graphml(H, '%s/%s.graphml' % (OUT, name))
    gl = [b for b in bl if b[2]]; cl = [b for b in bl if not b[2]]
    row = dict(graph=name, note=note, reads_in_graph=G.number_of_nodes() // 2, arcs_in_graph=G.number_of_edges(),
               blocks=len(bl), glued_blocks=len(gl), clean_blocks=len(cl),
               reads_in_blocks=sum(len(b[1]) for b in bl), vertices_written=H.number_of_nodes(), arcs_written=H.number_of_edges(),
               glued_reads=[len(b[1]) for b in gl], clean_reads=[len(b[1]) for b in cl],
               bases_in_blocks=sum(L[r] for b in bl for r in b[1]),
               largest_block_reads=len(bl[0][1]) if bl else 0)
    print(json.dumps(row), flush=True); return row


L0, gc0 = read_fa(FA0); L1, gc1 = read_fa(FA1)
A = nx.read_graphml(GALL); graph_reads = {v[:-1] for v in A}
rows = []
rows.append(describe('U', lambda: A.subgraph(max(nx.weakly_connected_components(A), key=len)).copy(), L0, 'collaborator graph, largest component'))
rows.append(describe('Un', lambda: A.subgraph({v for v in A if gc0[v[:-1]] >= GC_MIN}).copy(), L0, 'collaborator graph without mitochondrial-like reads'))
alive = {r for r in L1 if base(r) in graph_reads}
if ONLY is None or ONLY & {'C1', 'C2'}:
    ov = Overlaps(PAF)
    rows.append(describe('C1', lambda: ov.build({r for r in alive if gc1[r] >= GC_MIN}), L1, 'trimmed pieces of the collaborator read set, mitochondrial-like set aside'))
    def c2():
        st = {r for r in L1 if L1[r] >= 1000 and gc1[r] >= GC_MIN}; return ov.build(st - ov.contained(st, 1000))
    rows.append(describe('C2', c2, L1, 'trimmed pieces, mitochondrial-like set aside, contained pieces recomputed'))
    del ov
if 'orig_paf' in opt and (ONLY is None or 'U2' in ONLY):
    ov0 = Overlaps(opt['orig_paf'])
    def u2():
        st = {r for r in L0 if L0[r] >= 1000 and gc0[r] >= GC_MIN}; return ov0.build(st - ov0.contained(st, 1000))
    rows.append(describe('U2', u2, L0, 'original reads, mitochondrial-like set aside, contained reads recomputed (nothing cut)'))
rows = [r for r in rows if r]
info = dict(original_reads=len(L0), trimmed_pieces=len(L1), collaborator_graph_reads=len(graph_reads),
            mito_like_original_reads_in_graph=sum(1 for r in graph_reads if gc0[r] < GC_MIN),
            mito_like_pieces=sum(1 for r in alive if gc1[r] < GC_MIN), pieces_of_graph_reads=len(alive), graphs=rows)
json.dump(info, open(OUT + '/build_graphs%s.json' % ('_' + '_'.join(sorted(ONLY)) if ONLY else ''), 'w'), indent=1)
