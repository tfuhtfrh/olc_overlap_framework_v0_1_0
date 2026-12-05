#!/bin/bash
# usage: prepare_inputs.sh <input dir> <data dir> <read_cleaning_foldback dir> <python> [threads]
# <input dir> holds the region's HiFi reads (CHM13_chr2_88.5_91.2Mb.HiFi.fastq.gz) and reference
# (CHM13_chr2_88.5_91.2Mb.reference.fa).  Writes into <data dir>:
#   reads_orig.fa   all reads, one line per sequence
#   ava_orig.paf    all-vs-all overlaps, the same command as for the yeast reads (minimap2 -x ava-ont)
#   trim/reads_T2.fa, trim/pieces_T2.tsv   the support rule T2 of the read-cleaning notes, unchanged
#   ava_T2.paf      all-vs-all overlaps of the trimmed reads (a copy of ava_orig.paf when T2 changed no read)
#   orig_ref.paf, T2_ref.paf   reads against the reference (only used to judge results afterwards)
# minimap2 2.26.  The reference never enters a cleaning step, a score or a layout.
# -K 5M only makes minimap2 write its output in portions (progress can be watched); it does not change the overlaps.
set -e
IN=$1; D=$2; CLEAN=$3; PY=$4; T=${5:-4}
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
mkdir -p "$D/trim"
zcat "$IN/CHM13_chr2_88.5_91.2Mb.HiFi.fastq.gz" | awk 'NR%4==1{print ">" substr($1,2)} NR%4==2{print}' > "$D/reads_orig.fa"
awk 'NR==1{print ">region"; next} {printf "%s", $0} END{print ""}' "$IN/CHM13_chr2_88.5_91.2Mb.reference.fa" > "$D/ref.fa"
minimap2 -x map-hifi -c --secondary=no -t $T "$D/ref.fa" "$D/reads_orig.fa" > "$D/orig_ref.paf" 2> "$D/orig_ref.log"
minimap2 -x ava-ont -K 5M -t $T "$D/reads_orig.fa" "$D/reads_orig.fa" -o "$D/ava_orig.paf" 2> "$D/ava_orig.log"
( cd "$CLEAN" && $R s21_support_trim.py "$D/ava_orig.paf" "$D/reads_orig.fa" "$D/trim" T2 > "$D/trim/T2.log" 2>&1 )
if cmp -s "$D/reads_orig.fa" "$D/trim/reads_T2.fa"; then
  cp "$D/ava_orig.paf" "$D/ava_T2.paf"; cp "$D/orig_ref.paf" "$D/T2_ref.paf"; echo "T2 changed no read" > "$D/ava_T2.log"
else
  minimap2 -x ava-ont -K 5M -t $T "$D/trim/reads_T2.fa" "$D/trim/reads_T2.fa" -o "$D/ava_T2.paf" 2> "$D/ava_T2.log"
  minimap2 -x map-hifi -c --secondary=no -t $T "$D/ref.fa" "$D/trim/reads_T2.fa" > "$D/T2_ref.paf" 2> "$D/T2_ref.log"
fi
sha256sum "$D/reads_orig.fa" "$D/ref.fa" "$D/trim/reads_T2.fa"
