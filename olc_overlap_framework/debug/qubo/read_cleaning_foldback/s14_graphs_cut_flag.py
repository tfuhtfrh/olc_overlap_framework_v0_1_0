"""Step 14: what the graph looks like when fold-back reads are NOT deleted.

    python -I s14_graphs_cut_flag.py <scratch_dir> <flags_dir> <out.json> [graphml_dir]

<scratch_dir> holds work/ava.paf (original reads), r1/ (artefact fold-backs cut at the turn, real ones kept whole) and
r2/ (second pass of the same, plus reads split at "A joined to B" junctions), each with reads_*.fa and ava_*.paf.
<flags_dir> holds flags_round1.tsv / flags_round2.tsv from s12.

Everything is on the collaborator's terms unless said otherwise: the reads of the collaborator graph (its own list of
contained reads stays removed; the parts of a cut or split read count as that read), overlap >= 1 kb, identity >= 0.92,
end tolerance 1000 bp.  No reference genome anywhere.

Measures
  dual pairs      read pairs joined both in the same and in the opposite orientation
  strand-coupled  reads whose two faces (read+ and read-) lie in one strongly connected part of the graph: a walk along
                  the arcs can leave the read, come back reverse-complemented, and return.  (Counted over all strongly
                  connected parts, not only the largest one.)
  mirror split    whether the main component is its own mirror image (both strands glued together) or not
"""
import sys, json, collections, csv
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
S, FD, outp = sys.argv[1:4]; gdir = sys.argv[4] if len(sys.argv) > 4 else None
base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
gc = BaseKey(json.load(open('out/s4_gc.json')))
T1 = json.load(open('out/s11_turn_support.json'))['fold']            # original reads
T2 = json.load(open('out/s11_turn_support_round2.json'))['fold']     # reads after round 1
T3 = json.load(open('out/s11_turn_support_round3.json'))['fold']     # reads after round 2
art1 = {r for r, f in T1.items() if f['class'] == 'artefact_cut' and f['kind'] == 'foldback'}
flags = {}
for k in (1, 2):
    for row in csv.DictReader(open('%s/flags_round%d.tsv' % (FD, k)), delimiter='\t'): flags.setdefault(row['read'], []).append(row)
res = []

def fa_len(path):
    L = {}
    for line in open(path):
        if line[0] == '>': name = line[1:].strip()
        else: L[name] = len(line.strip())
    return L

def measure(name, G, seqlen, note=''):
    P = collections.defaultdict(set)
    for u, v in G.edges(): P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
    dual = [p for p, o in P.items() if len(o) == 2 and len(p) == 2]
    wcc = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    Cm = wcc[0]; cr = {x[:-1] for x in Cm}
    selfmirror = any(x[:-1] + ('-' if x[-1] == '+' else '+') in Cm for x in list(Cm)[:1])
    coupled = 0; big = 0
    for C in nx.strongly_connected_components(G):
        if len(C) < 2: continue
        k = sum(1 for x in C if x[-1] == '+' and x[:-1] + '-' in C); coupled += k; big = max(big, k)
    s = dict(config=name, reads_with_overlaps=len({r for p in P for r in p}), arcs=G.number_of_edges(), adjacent_pairs=len(P),
             dual_pairs=len(dual), dual_reads=len({r for p in dual for r in p}), main_reads=len(cr),
             main_bases=sum(seqlen[r] for r in cr), main_is_own_mirror=selfmirror, strand_coupled_reads=coupled, strand_coupled_largest=big)
    print('\n== %s %s' % (name, note))
    print('   reads with overlaps %(reads_with_overlaps)d, arcs %(arcs)d, adjacent pairs %(adjacent_pairs)d | DUAL pairs %(dual_pairs)d on %(dual_reads)d reads | '
          'main component %(main_reads)d reads, %(main_bases)d bp, own mirror image: %(main_is_own_mirror)s | strand-coupled reads %(strand_coupled_reads)d (largest part %(strand_coupled_largest)d)' % s, flush=True)
    res.append(s); return dual

# ---------------------------------------------------------------- original reads
ov = Overlaps(S + '/work/ava.paf'); L0 = {r: len(s) for r, s in load_reads().items()}
G0 = ov.build(graph_reads)
measure('A0 collaborator graph as it is', G0, L0)
measure('A4 delete artefact fold-back reads (real ones stay)', ov.build(graph_reads - art1), L0, '[%d reads deleted]' % len(art1 & graph_reads))
# graph rule only, reads untouched: drop both arcs of every dual pair
P = collections.defaultdict(set)
for u, v in G0.edges(): P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
H = G0.copy(); H.remove_edges_from([(u, v) for u, v in G0.edges() if len(P[frozenset((u[:-1], v[:-1]))]) == 2])
measure('G1 graph rule: drop the arcs of every dual pair (reads untouched)', H, L0)
# graph rule only: a flagged fold-back read may end a path but not continue it (its + face keeps incoming arcs only)
H = G0.copy(); H.remove_edges_from([(u, v) for u, v in G0.edges() if (u[:-1] in art1 and u[-1] == '+') or (v[:-1] in art1 and v[-1] == '-')])
measure('G2 graph rule: flagged fold-back reads are dead ends (reads untouched)', H, L0)
del ov

# ---------------------------------------------------------------- cut and flag
def describe(r, T):
    f = T.get(r); tags = []
    if f: tags.append({'artefact_cut': 'self-inverted, unsupported (%s)' % f['kind']}.get(f['class'], 'REAL inverted structure'))
    for row in flags.get(base(r), []):
        if row['action'] != 'kept_whole': tags.append(row['action'])
    return ', '.join(tags) or 'plain'

for tag, T, label in (('r1', T2, 'D1 artefact fold-backs cut at the turn and flagged, real ones kept whole'),
                      ('r2', T3, 'D2 = D1 + second pass + reads split at "A joined to B" junctions')):
    L = fa_len('%s/%s/reads_%s.fa' % (S, tag, tag)); ov = Overlaps('%s/%s/ava_%s.paf' % (S, tag, tag))
    alive = {r for r in L if base(r) in graph_reads}
    G = ov.build(alive); dual = measure(label, G, L, '[%d reads/parts]' % len(alive))
    kinds = collections.Counter()
    for p in dual:
        d = [describe(r, T) for r in p]
        kinds['a REAL inverted structure in the pair' if any('REAL' in x for x in d) else
              'a self-inverted read without support in the pair' if any('unsupported' in x for x in d) else 'neither'] += 1
    print('   dual pairs by cause:', dict(kinds))
    cnt = collections.Counter(r for p in dual for r in p)
    for r, k in cnt.most_common(8): print('      %-22s in %3d dual pairs | %6d bp | GC %.2f | %s' % (r, k, L[r], gc[r], describe(r, T)))
    # what the cut gave back: overlaps at the turn end of a cut read
    if tag == 'r1':
        n = collections.Counter()
        for r, rows in flags.items():
            row = rows[0]
            if row['action'] != 'cut_at_turn' or r not in alive: continue
            n['cut reads in the graph'] += 1
            left_kept = row['kept_from'] == '0'
            turn_end = G.out_degree(r + '+') if left_kept else G.in_degree(r + '+')
            far_end = G.in_degree(r + '+') if left_kept else G.out_degree(r + '+')
            n['with overlaps at the turn end'] += turn_end > 0; n['with overlaps at the other end'] += far_end > 0
            n['arcs at turn ends'] += turn_end
        print('   what cutting gives back:', dict(n))
    # same reads, uncut self-inverted artefacts additionally treated as dead ends
    bad = {r for r, f in T.items() if f['class'] == 'artefact_cut' and r in alive}
    H = G.copy(); H.remove_edges_from([(u, v) for u, v in G.edges() if (u[:-1] in bad and u[-1] == '+') or (v[:-1] in bad and v[-1] == '-')])
    measure(label.split()[0] + 'e + the %d still self-inverted, unsupported reads as dead ends' % len(bad), H, L)
    if gdir:
        Cm = max(nx.weakly_connected_components(G), key=len)
        nx.write_graphml(G.subgraph(sorted(Cm)).copy(), '%s/cbs1190_%s_cutflag_main.graphml' % (gdir, tag))
    # for reference: containment recomputed on the cut reads (package tolerance), not the collaborator list
    al = {r for r in L if L[r] >= 1000}; al -= ov.contained(al, 1000)
    Gc = ov.build(al); measure(label.split()[0] + 'c same reads, contained reads recomputed (>= 1 kb; <= 1000 bp uncovered)', Gc, L, '[%d reads/parts]' % len(al))
    if gdir:
        Cm = max(nx.weakly_connected_components(Gc), key=len)
        nx.write_graphml(Gc.subgraph(sorted(Cm)).copy(), '%s/cbs1190_%s_cutflag_recontained_main.graphml' % (gdir, tag))
    del ov
json.dump(res, open(outp, 'w'), indent=1)
