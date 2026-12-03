"""Step 10: what still ties the two strands together after cleaning (graph C2)?

    python -I s10_residual.py <cbs1190_C2_cut_drop_rules123_main.graphml>
"""
import sys, json, collections
import networkx as nx
G = nx.read_graphml(sys.argv[1]); gc = json.load(open('out/s4_gc.json'))
O = json.load(open('out/s9_other_chimeras.json')); sw, gap = set(O['gc_switch']), set(O['coverage_gap'])
F = json.load(open('out/s5_foldback.json'))['fold']; cut = set(json.load(open('out/s7a_split_table.json')))
S = max(nx.strongly_connected_components(G), key=len); sr = {x[:-1] for x in S}
reads = {x[:-1] for x in G}
print('C2 main: reads', len(reads), '| largest strongly connected part: reads', len(sr))
for name, rs in (('whole main component', reads), ('strongly connected part', sr)):
    print('  %-24s AT-rich %d, cut fold-back reads %d, inverted repeat with spacer %d, GC-switch %d, coverage-gap %d' % (
        name, sum(gc[r] < 0.27 for r in rs), len(rs & cut), sum(1 for r in rs if r in F and F[r]['kind'] != 'foldback'), len(rs & sw), len(rs & gap)))
# reads whose removal splits the strands: try removing the suspicious reads
def both_faces(H):
    S = max(nx.strongly_connected_components(H), key=len); return sum(1 for x in S if x[-1] == '+' and x[:-1] + '-' in S)
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
for name, bad in (('inverted repeat with spacer', {r for r in reads if r in F and F[r]['kind'] != 'foldback'}),
                  ('+ GC-switch + coverage-gap reads', {r for r in reads if (r in F and F[r]['kind'] != 'foldback') or r in sw or r in gap}),
                  ('+ AT-rich reads', {r for r in reads if (r in F and F[r]['kind'] != 'foldback') or r in sw or r in gap or gc[r] < 0.27})):
    H = G.subgraph([x for x in G if x[:-1] not in bad])
    wc = max(nx.weakly_connected_components(H), key=len)
    print('  without %-34s (%3d reads): reads with both faces in one strongly connected part: %d ; largest component has both strands of %d reads' % (
        name, len(bad), both_faces(H), sum(1 for x in wc if x[-1] == '+' and flip(x) in wc)))
