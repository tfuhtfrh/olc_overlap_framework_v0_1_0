#!/bin/bash
# usage: run_selected.sh <input dir> <data dir of prepare_inputs.sh> <work dir> <read_cleaning_foldback dir> <mimo dir>
#                        <objective_design/scripts dir> <python> [processes=4] [max_err=0.001]
# The selected setting of the notes (README.md, "E") from the prepared inputs to the comparison with the reference:
#   1. keep the reads whose own quality values promise at most max_err errors per base,
#   2. overlaps among the kept reads (rows of the all-vs-all PAF), identity threshold read off at the valley of their
#      dv histogram,
#   3. support rule T2 of the read-cleaning notes, unchanged (the run stops if it cuts a read: overlaps would have to be recomputed),
#   4. contained reads out, overlap graph (build_graph.py; every other number as for the yeast reads),
#   5. export, base-level alignment of the overlapping part of each read pair, scores, two-strand compression, MILP,
#   6. draft sequence of the layout and its comparison with the reference.
# The reference is used in step 6 and for the read positions that judge the layout, nowhere else.
# Paths must be absolute.  Outputs with read names (scored.json, voted.json, export.log, *.fa, *.paf) are not for the public repository.
set -e
IN=$1; D=$2; W=$3; CLEAN=$4; M=$5; OBJ=$6; PY=$7; NP=${8:-4}; MAXE=${9:-0.001}
HERE=$(cd "$(dirname "$0")" && pwd)
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
Q=$D/q30; mkdir -p "$Q/trim" "$W/graphs" "$W/out"
$R $HERE/quality_filter.py "$IN/CHM13_chr2_88.5_91.2Mb.HiFi.fastq.gz" $Q/reads.fa $Q/quality_filter.json max_err=$MAXE > $Q/quality_filter.log
$R $HERE/subset_paf.py $D/ava_orig.paf $Q/reads.fa $Q/ava.paf > $Q/ava.json
IMIN=$($PY -I -c "import json,sys; print(1 - json.load(open(sys.argv[1]))['valley_dv'])" $Q/ava.json)
echo "identity threshold from the data: $IMIN"
$R $HERE/subset_paf.py $Q/ava.paf $Q/reads.fa $Q/ava.sel.paf min_identity=$IMIN > $Q/ava.sel.json
( cd "$CLEAN" && $R s21_support_trim.py $Q/ava.paf $Q/reads.fa $Q/trim T2 > $Q/trim/T2.log 2>&1 )
cmp -s $Q/reads.fa $Q/trim/reads_T2.fa || { echo "the support rule cut reads: recompute the overlaps of $Q/trim/reads_T2.fa first"; exit 1; }
$R $HERE/build_graph.py "$CLEAN" $Q/reads.fa $Q/ava.sel.paf $W/graphs/S.graphml $W/graphs/S.build.json imin=$IMIN > $W/graphs/S.build.log
minimap2 -x map-hifi -c --secondary=no -t $NP $D/ref.fa $Q/reads.fa > $Q/ref.paf 2> $Q/ref.log
ALIGN_SCRIPT=$HERE/align_edges_window.py bash $HERE/run_graph.sh "$W" "$M" "$OBJ" "$PY" S $Q/reads.fa $Q/ref.paf $NP tl=300 jobs=1
C=$W/out/S/check; mkdir -p $C
$R $HERE/make_draft.py $W/out/S/voted.json $W/out/S/aln.pkl $Q/reads.fa $C/draft.fa > $C/draft.log
minimap2 -t $NP -x asm5 -c --eqx $D/ref.fa $C/draft.fa > $C/draft_vs_ref.paf 2> $C/draft_vs_ref.log
$R $HERE/compare_ref.py $C/draft_vs_ref.paf $(awk 'NR==2{print length($0)}' $D/ref.fa) > $C/draft_vs_ref.json
sha256sum $C/draft.fa
