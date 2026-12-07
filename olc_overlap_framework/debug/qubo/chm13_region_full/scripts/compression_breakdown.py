"""What the "hide only blocks that pay" compression pass hides in the largest block of a scored graph.  Numbers only.

    python compression_breakdown.py <mimo dir> <scored.json> [variant=voted]

Runs compress_strand(size_aware=True) exactly as solve_blocks.py does and reports: the terms of the model before
(vertices + arcs) and after (vertices + virtual start/end vertices + arcs + pair corrections), what was removed (hidden
vertices, arcs that touch them) and what was added (arcs through hidden blocks, virtual vertices, pair corrections),
every hidden block (vertices, entries, exits, arcs inside, arcs to the outside, span on the reference), and per 100 kb
of the reference how many reads are hidden / visible.  Reference positions are only used for this description.
"""
import sys, json, time, collections
M, SCORED = sys.argv[1:3]; VAR = dict(a.split('=') for a in sys.argv[3:]).get('variant', 'voted')
sys.argv = ['x', M, SCORED, VAR, '-', 'tl=300']
sys.path.insert(0, M + '/cbs1190_cleaned')
import solve_blocks as sb                                        # noqa: E402   (reads the graph at import, like the solve)
from mimo_strand import compress_strand                          # noqa: E402
import networkx as nx                                            # noqa: E402
C, n, gl = sb.BLOCKS[0]; Q, H = sb.problem(C); T = sb.TRUTH
t = time.time(); K = compress_strand(Q, size_aware=True, log=lambda s: print(s, file=sys.stderr, flush=True))
vis = {k for k, d in K.nodes.items() if d['kind'] == 'orig'}; hid = set(C) - vis; hr = {v[:-1] for v in hid}
kinds = collections.Counter(d['kind'] for d in K.nodes.values()); through = sum(1 for e in K.edges if e['via'] is not None)
touch = sum(1 for u, v in H.edges() if u in hid or v in hid)


def block(c):
    ins = {u for v in c for u in H.predecessors(v) if u not in c}; outs = {w for v in c for w in H.successors(v) if w not in c}
    pos = [T[v[:-1]] for v in c if v[:-1] in T]
    return dict(vertices=len(c), entries=len(ins), exits=len(outs), arcs_inside=H.subgraph(c).number_of_edges(),
                arcs_to_outside=sum(1 for u, v in H.edges() if (u in c) != (v in c)),
                reference_from_kb=round(min(p[1] for p in pos) / 1000), reference_to_kb=round(max(p[2] for p in pos) / 1000))


bins = collections.defaultdict(lambda: [0, 0])
for r in {v[:-1] for v in C}:
    if r in T: bins[int(((T[r][1] + T[r][2]) / 2) // 100000)][0 if r in hr else 1] += 1
removed = len(hid) + touch; added = kinds['start'] + kinds['end'] + through + len(K.pairs)
print(json.dumps(dict(
    reads=n, terms_before=len(C) + H.number_of_edges(), vertices_before=len(C), arcs_before=H.number_of_edges(),
    terms_after=len(K.nodes) + len(K.edges) + len(K.pairs), vertices_after=kinds['orig'], virtual_start=kinds['start'], virtual_end=kinds['end'],
    arcs_after=len(K.edges), arcs_between_visible_vertices=len(K.edges) - through, arcs_through_hidden_blocks=through,
    pair_corrections=len(K.pairs), pair_corrections_between_a_block_and_its_mirror=K.stats.get('pairs_between_mirror_components'),
    pairs_forbidden=sum(1 for k in K.pairs.values() if k == sb.NEG),
    hidden_vertices=len(hid), hidden_reads=len(hr), hidden_reads_with_both_orientations_hidden=sum(1 for r in hr if r + '+' in hid and r + '-' in hid),
    arcs_touching_hidden_vertices=touch, terms_removed=removed, terms_added=added, check=len(C) + H.number_of_edges() - removed + added,
    reads_kept_in_both_orientations_by_the_orientation_step=K.stats.get('reads_with_both_faces'),
    hidden_blocks=[block(c) for c in sorted(nx.weakly_connected_components(H.subgraph(hid)), key=lambda c: (-len(c), min(c)))],
    reads_per_100kb_of_reference_hidden_visible={str(k * 100): bins[k] for k in sorted(bins)}, seconds=round(time.time() - t, 1)), indent=1))
