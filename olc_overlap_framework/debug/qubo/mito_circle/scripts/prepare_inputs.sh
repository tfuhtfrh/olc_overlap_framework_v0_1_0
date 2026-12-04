#!/bin/bash
# usage: prepare_inputs.sh <work dir> <original reads .fasta.gz> <cut reads .fasta.gz> <reference .fa.gz> <mito contig> <python>
# Unpacks the inputs into <work dir>/data and makes the alignments every later step reads:
#   reads_ge500.fa   original reads of at least 500 bp            ava_orig.paf  their all-vs-all overlaps
#   reads_P2.fa      the reads cut at fold-backs (cleaning notes) ava_P2.paf    their all-vs-all overlaps
#   orig_ref.paf, P2_ref.paf   both sets against the reference (only used to judge)
#   ref_mito2.fa     the reference with the mitochondrial contig written twice in a row (positions on a circle)
# About 10 minutes on 4 cores.  Nothing here goes into the public repository.
set -e
W=$1; ORIG=$2; CUT=$3; REF=$4; MITO=$5; PY=$6
mkdir -p "$W/data"; cd "$W/data"
gunzip -c "$ORIG" > reads_orig.fa; gunzip -c "$CUT" > reads_P2.fa; gunzip -c "$REF" > ref.fa
awk 'BEGIN{RS=">"; ORS=""} NR>1 {n=index($0,"\n"); name=substr($0,1,n-1); seq=substr($0,n+1); gsub("\n","",seq); if (length(seq)>=500) print ">" name "\n" seq "\n"}' reads_orig.fa > reads_ge500.fa
$PY - "$MITO" <<'PYEOF'
import sys
name = None; seqs = {}; order = []
for line in open('ref.fa'):
    if line[0] == '>': name = line[1:].split()[0]; seqs[name] = []; order.append(name)
    else: seqs[name].append(line.strip())
with open('ref_mito2.fa', 'w') as f:
    for n in order:
        s = ''.join(seqs[n])
        if n == sys.argv[1]: print(n, len(s)); s = s + s
        f.write('>%s\n%s\n' % (n, s))
PYEOF
minimap2 -x ava-ont -t 4 reads_ge500.fa reads_ge500.fa -o ava_orig.paf 2> ava_orig.log
minimap2 -x map-ont -c --secondary=no -t 4 ref.fa reads_orig.fa > orig_ref.paf 2> orig_ref.log
minimap2 -x ava-ont -t 4 reads_P2.fa reads_P2.fa -o ava_P2.paf 2> ava_P2.log
minimap2 -x map-ont -c --secondary=no -t 4 ref.fa reads_P2.fa > P2_ref.paf 2> P2_ref.log
sha256sum reads_orig.fa reads_P2.fa ref.fa reads_ge500.fa ref_mito2.fa
