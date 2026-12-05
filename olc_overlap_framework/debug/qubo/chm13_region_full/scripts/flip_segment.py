"""A copy of a one-record FASTA with one interval replaced by its reverse complement.

    python flip_segment.py <in .fa> <from> <to> <out .fa>

Used only to judge a draft afterwards: when a draft differs from the reference by the orientation of one segment
(here the middle of a palindrome), comparing it with the reference in which that segment is turned round shows
whether anything else differs.  Coordinates are 0-based, end exclusive.
"""
import sys
FA, A, B, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
name = None; parts = []
for line in open(FA):
    if line[0] == '>':
        assert name is None, 'one record expected'; name = line[1:].split()[0]
    else: parts.append(line.strip())
s = ''.join(parts); comp = str.maketrans('ACGTacgt', 'TGCAtgca')
s = s[:A] + s[A:B].translate(comp)[::-1] + s[B:]
open(OUT, 'w').write('>%s_flipped_%d_%d\n%s\n' % (name, A, B, s))
print(len(s))
