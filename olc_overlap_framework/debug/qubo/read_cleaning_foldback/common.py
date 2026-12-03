"""Shared loaders for the CBS1190 dual-orientation analysis (2026-12-03).

The data are not in this repository.  The folder named by the environment variable CBS_DATA must hold the
collaborator's graph (contained_removed.pkl), the reads (hinge_reads.fasta.gz) and safe_pickle.py, a restricted
Unpickler that only resolves basic types and networkx graphs (safe_load).
"""
import sys, os, gzip, collections
DATA = os.environ.get('CBS_DATA', '.')
sys.path.insert(0, DATA)

_COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
def rc(s): return s.translate(_COMP)[::-1]

def load_graph():
    from safe_pickle import safe_load
    return safe_load(os.path.join(DATA, 'contained_removed.pkl'))

def load_reads(path=None):
    path = path or os.path.join(DATA, 'hinge_reads.fasta.gz')
    seqs = {}; name = None; buf = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line[0] == '>':
                if name is not None: seqs[name] = ''.join(buf)
                name = line[1:].strip().split()[0]; buf = []
            else: buf.append(line.strip())
    if name is not None: seqs[name] = ''.join(buf)
    return seqs

def paf_rows(M):
    """One record per PAF row used by the builder: {row: attrs}.  Coordinates are PAF (t on + strand)."""
    rows = {}
    for u, v, d in M.edges(data=True):
        r = d['paf_row']
        if r not in rows:
            rows[r] = {k: d[k] for k in ('q','t','strand','identity','matches','block_len','aln_span',
                                         'qstart','qend','qlen','tstart','tend','tlen')}
    return rows

def main_component_reads(M):
    import networkx as nx
    C = max(nx.weakly_connected_components(M), key=len)
    return {x[:-1] for x in C}

def pair_orientations(M, reads=None):
    """{frozenset(A,B): {'same': [rows], 'opp': [rows]}} from the oriented arcs."""
    P = collections.defaultdict(lambda: {'same': set(), 'opp': set()})
    for u, v, d in M.edges(data=True):
        a, b = u[:-1], v[:-1]
        if a == b: continue
        if reads is not None and (a not in reads or b not in reads): continue
        P[frozenset((a, b))]['same' if u[-1] == v[-1] else 'opp'].add(d['paf_row'])
    return P

def read_paf(path):
    """Yield (q, ql, qs, qe, strand, t, tl, ts, te, identity) from `minimap2 -x ava-ont` output (identity = 1 - dv).
    ava-ont reports each pair once (query name <= target name) and keeps a read's hits to itself off the diagonal."""
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        for line in f:
            c = line.rstrip('\n').split('\t')
            dv = None
            for x in c[12:]:
                if x.startswith('dv:f:'): dv = float(x[5:]); break
            idn = 1.0 - dv if dv is not None else int(c[9]) / max(1, int(c[10]))
            yield c[0], int(c[1]), int(c[2]), int(c[3]), c[4], c[5], int(c[6]), int(c[7]), int(c[8]), idn

class BaseKey(dict):
    """Per-read table that also answers for the parts of a split read: '<read>~2' -> entry of '<read>'."""
    def __missing__(self, k): return self[k.split('~')[0]]
