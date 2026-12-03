"""Restricted unpickler for graphs received from outside (no arbitrary code execution).

Pickles are read with a restricted Unpickler that only resolves a fixed
allow-list of classes; anything else raises.
"""
import io, pickle, pickletools, collections, json, os
import numpy as np
import networkx as nx

ALLOWED = {
    ('builtins', n) for n in ('dict', 'list', 'tuple', 'set', 'frozenset', 'str', 'int', 'float',
                              'bool', 'complex', 'bytes', 'bytearray', 'object', 'slice', 'range')
} | {
    ('collections', 'OrderedDict'), ('collections', 'defaultdict'), ('collections', 'Counter'),
    ('collections', 'deque'),
    ('fractions', 'Fraction'), ('decimal', 'Decimal'),
    ('copyreg', '_reconstructor'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy._core.numeric', '_frombuffer'), ('numpy.core.numeric', '_frombuffer'),
}
NX_MODULES = {'networkx.classes.digraph', 'networkx.classes.multidigraph', 'networkx.classes.graph',
              'networkx.classes.multigraph', 'networkx.classes.reportviews', 'networkx.classes.coreviews'}
NX_CLASSES = {'DiGraph', 'MultiDiGraph', 'Graph', 'MultiGraph'}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED or (module in NX_MODULES and (name in NX_CLASSES or name.endswith('View'))):
            return super().find_class(module, name)
        if module.startswith('numpy') and name.endswith('DType'):   # numpy dtype classes, e.g. dtypes.Float64DType
            return super().find_class(module, name)
        raise pickle.UnpicklingError('blocked class %s.%s' % (module, name))


def referenced_globals(path):
    """List (module, name) pairs a pickle references, without loading it."""
    out = set()
    with open(path, 'rb') as f:
        data = f.read()
    strings = []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8'):
            strings.append(arg)
        elif op.name == 'GLOBAL':
            out.add(tuple(arg.split(' ', 1)))
        elif op.name == 'STACK_GLOBAL':
            out.add((strings[-2], strings[-1]) if len(strings) >= 2 else ('?', '?'))
        if op.name not in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8', 'MEMOIZE', 'BINPUT', 'LONG_BINPUT'):
            pass
    return sorted(out)


def safe_load(path):
    with open(path, 'rb') as f:
        return SafeUnpickler(f).load()
