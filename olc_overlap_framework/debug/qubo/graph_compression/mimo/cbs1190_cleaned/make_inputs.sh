#!/bin/bash
# usage: make_inputs.sh <data dir> [threads]
# The data dir holds reads_T2.fa (trimmed reads), reads_orig.fa (original reads) and ref.fa (reference).
# Writes the all-vs-all overlaps that build_graphs.py needs, and the reads against the reference.
# The reference is used only to judge results afterwards.  minimap2 2.26; about 4 minutes per all-vs-all run on 4 threads.
set -e
cd "$1"; T=${2:-4}
minimap2 -x ava-ont -t $T reads_T2.fa reads_T2.fa -o ava_T2.paf 2> ava_T2.log
awk 'BEGIN{RS=">"; ORS=""} NR>1 {n=index($0,"\n"); name=substr($0,1,n-1); seq=substr($0,n+1); gsub("\n","",seq); if (length(seq)>=500) print ">" name "\n" seq "\n"}' reads_orig.fa > reads_ge500.fa
minimap2 -x ava-ont -t $T reads_ge500.fa reads_ge500.fa -o ava_orig.paf 2> ava_orig.log
minimap2 -x map-ont -c --secondary=no -t $T ref.fa reads_T2.fa > T2_ref.paf 2> T2_ref.log
minimap2 -x map-ont -c --secondary=no -t $T ref.fa reads_orig.fa > orig_ref.paf 2> orig_ref.log
