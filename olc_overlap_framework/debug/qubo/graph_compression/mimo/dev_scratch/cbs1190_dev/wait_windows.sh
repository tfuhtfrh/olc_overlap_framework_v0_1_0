#!/bin/bash
# wait until the window checks have finished, then print their summaries
SP=${SCRATCH:-.}
until [ "$(pgrep -f check_pieces.py | wc -l)" = "0" ]; do
  python3 -c "import time; time.sleep(30)"
done
for f in pieces_windows100 pieces_windows80_both; do
  echo "== $f rows $(grep -c kind $SP/$f.log)"
  grep SUMMARY $SP/$f.log
  grep -c '"same": false' $SP/$f.log
done
