#!/bin/bash
# Lane runner, earlier form of chain_slurm4.sh (see there): every fastv* spec, fastv_rows included, runs with
# --attn-impl eager.  The lane files written by scripts/make_role_sets.py call this script.
# usage: scripts/chain_slurm3.sh <model> <model_path> <split.jsonl> <out_dir> <tag> <method[:extra eval.run args]> ...
E=${GRIP_ROOT:-${E:-$PWD}}
MODEL=$1; MPATH=$2; SPLIT=$3; OUT=$4; TAG=$5; shift 5
LOG=$E/tmp/$TAG.log
mkdir -p $E/tmp/full
FULL=$E/tmp/full/$TAG.log
cd "$(dirname "$0")/.."
{
for SPEC in "$@"; do
  M=${SPEC%%:*}; X=""; [ "$SPEC" != "$M" ] && X=${SPEC#*:}
  case $M in fastv*) X="$X --attn-impl eager";; esac   # official PyramidDrop / SparseVLM compute their own attention
  echo "=== $(date +%H:%M) $MODEL $M $X"
  echo "=== $(date +%F_%T) $MODEL $M $X" >> $FULL
  python -m eval.run --model $MODEL --model-path $MPATH --method $M --kpid both $X \
    --split $SPLIT --out $OUT --retry-errors 2>&1 | tee -a $FULL | grep --line-buffered -E "^\[run\]|Traceback|Error"
done
echo "CHAIN_DONE_$TAG"
} >> $LOG 2>&1
