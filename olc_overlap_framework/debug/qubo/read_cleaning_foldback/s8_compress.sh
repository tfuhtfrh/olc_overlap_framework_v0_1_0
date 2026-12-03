#!/bin/bash
# Step 8: run the bidirected compression (../graph_compression/bidirected/cbs1190) (strategy "min", objective B) on cleaned main components.
#   bash s8_compress.sh <graphml_dir> <scratch_dir> <tag> ...
# Logs go to out/s8_<tag>.log.  Compressed graphs (large, contain read names) stay in the scratch dir.
R7=${BIDIRECTED_DIR:?set BIDIRECTED_DIR to the folder that holds comp1.py and size_aware.py}
GD=$1; SC=$2; shift 2
for tag in "$@"; do
  ( export PYTHONHASHSEED=0
    python3 $R7/comp1.py $GD/cbs1190_${tag}_main.graphml weight_b 0 min $SC/comp_${tag}.json > out/s8_${tag}.log 2>&1 &&
    python3 $R7/size_aware.py $GD/cbs1190_${tag}_main.graphml weight_b 0 $SC/comp_${tag}.json $SC/comp_${tag}_sizeaware.json >> out/s8_${tag}.log 2>&1 ) &
done
wait
