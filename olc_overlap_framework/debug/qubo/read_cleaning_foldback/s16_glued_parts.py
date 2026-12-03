"""Step 16: the parts of the cleaned graph where both strands are still glued together - what are they made of?

    python -I s16_glued_parts.py <scratch_dir>

Reads after cut + flag + split (r2).  Two read sets: D2 (collaborator read set) and D2c (contained reads recomputed).
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
S = sys.argv[1]; base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
gc = BaseKey(json.load(open('out/s4_gc.json')))
T3 = json.load(open('out/s11_turn_support_round3.json'))['fold']
real = {r for r, f in T3.items() if f['class'] != 'artefact_cut'}; unsup = {r for r, f in T3.items() if f['class'] == 'artefact_cut'}
L = {}
for line in open(S + '/r2/reads_r2.fa'):
    if line[0] == '>': name = line[1:].strip()
    else: L[name] = len(line.strip())
ov = Overlaps(S + '/r2/ava_r2.paf')
def coupled_reads(G):
    out = set()
    for C in nx.strongly_connected_components(G):
        if len(C) > 1: out |= {x[:-1] for x in C if x[-1] == '+' and x[:-1] + '-' in C}
    return out
def glued(G):
    res = []
    for C in nx.weakly_connected_components(G):
        reads = {x[:-1] for x in C}
        if len(reads) >= 5 and len(reads) * 2 == len(C): res.append(reads)
    return sorted(res, key=len, reverse=True)
AT = lambda rs: sum(1 for r in rs if gc[r] < 0.27)
for label, alive in (('D2 ', {r for r in L if base(r) in graph_reads}), ('D2c', None)):
    if alive is None: alive = {r for r in L if L[r] >= 1000}; alive -= ov.contained(alive, 1000)
    for smin in (1000, 2000):
        G = ov.build(alive, smin=smin); cr = coupled_reads(G)
        print('\n%s overlap >= %d: reads with overlaps %d | strand-coupled %d (AT-rich %d, flagged REAL %d, flagged unsupported %d)' % (
            label, smin, sum(1 for r in alive if G.degree(r + '+') > 0), len(cr), AT(cr), len(cr & real), len(cr & unsup)))
        for name, drop in (('REAL', real), ('unsupported', unsup), ('REAL + unsupported', real | unsup), ('AT-rich reads', {r for r in alive if gc[r] < 0.27})):
            H = ov.build(alive - drop, smin=smin); c2 = coupled_reads(H)
            print('     without %-20s (%4d reads): strand-coupled %4d ; glued groups of >= 5 reads: %s' % (
                name, len(drop & alive), len(c2), ', '.join('%d reads (AT-rich %d)' % (len(g), AT(g)) for g in glued(H)[:4]) or 'none'))
        print('     glued groups now: %s' % ', '.join('%d reads (AT-rich %d, REAL %d, unsupported %d)' % (len(g), AT(g), len(g & real), len(g & unsup)) for g in glued(G)[:4]))
