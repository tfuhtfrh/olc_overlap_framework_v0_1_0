#!/bin/bash
# usage: check_circle.sh <work dir> <scripts dir (this folder)> <objective_design/scripts dir> <python> <name> <doubled-mito reference .fa> <mito contig> <mito length> [polish rounds=3]
# After run_mito.sh: draft of the circle from the tour, polishing with all cleaned reads (racon; the sequence is rotated by
# half its length between rounds so that its two ends get polished too), and three comparisons:
#   the cleaned reads on the circle (draft and polished) and, for contrast, on the reference;
#   the circle against the reference.
# The reference is only compared with; nothing here feeds back into the layout.  Writes out/<name>/check/ ; *.fa and *.paf there are not for the public repository.
set -e
W=$1; HERE=$2; OBJ=$3; PY=$4; X=$5; REF2=$6; MITO=$7; GLEN=$8; ROUNDS=${9:-3}
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
cd "$W"; C=out/$X/check; mkdir -p $C
$R $HERE/make_draft.py $OBJ out/$X/voted.json out/$X/aln.pkl clean/$X.fa $C/draft.fa > $C/draft.log
double() { $PY -c "
import sys
s=''.join(l.strip() for l in open(sys.argv[1]) if l[0]!='>'); open(sys.argv[2],'w').write('>circle\n'+s+s+'\n'); print(len(s))" $1 $2; }
rotate() { $PY -c "
import sys
s=''.join(l.strip() for l in open(sys.argv[1]) if l[0]!='>'); h=len(s)//2; open(sys.argv[2],'w').write('>circle\n'+s[h:]+s[:h]+'\n')" $1 $2; }
cp $C/draft.fa $C/cur.fa
for i in $(seq 1 $ROUNDS); do
  minimap2 -x map-ont -t 4 $C/cur.fa clean/$X.fa > $C/pol$i.paf 2> $C/pol$i.log
  racon -t 4 clean/$X.fa $C/pol$i.paf $C/cur.fa > $C/pol$i.fa 2>> $C/pol$i.log
  rotate $C/pol$i.fa $C/cur.fa
done
cp $C/cur.fa $C/polished.fa
: > $C/summary.txt
for v in draft polished; do
  n=$(double $C/$v.fa $C/$v.x2.fa)
  minimap2 -x map-ont -c -t 4 --secondary=no $C/$v.x2.fa clean/$X.fa > $C/reads_on_$v.paf 2> /dev/null
  echo "reads_on_$v $($R $HERE/circle_stats.py reads $C/reads_on_$v.paf circle $n)" >> $C/summary.txt
  minimap2 -x asm20 -c --eqx -t 4 $REF2 $C/$v.fa > $C/${v}_vs_ref.paf 2> /dev/null
  $R $HERE/circle_stats.py compare $C/${v}_vs_ref.paf $MITO $GLEN $n > $C/${v}_vs_ref.json
done
echo "reads_on_reference $($R $HERE/circle_stats.py reads out/$X/reads_ref2.paf $MITO $GLEN)" >> $C/summary.txt
cat $C/summary.txt
