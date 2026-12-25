#!/bin/bash
# Lane runner: one model, one split, a list of method specs run one after another with eval.run.
# usage: scripts/chain_slurm4.sh <model> <model_path> <split.jsonl> <out_dir> <tag> <method[:extra eval.run args]> ...
#   e.g. scripts/chain_slurm4.sh qwen2.5-vl-7b Qwen/Qwen2.5-VL-7B-Instruct data/v2_dev.jsonl preds/frame_dev lane1 \
#          "frame-r30-qd75:--kpid on" "ivcprune:--ratios 0.1111111111 0.0555555556"
# Every spec runs with both position-id policies (--kpid both) unless its extra arguments say otherwise, and rows that
# raised earlier (e.g. out of memory) are predicted again (--retry-errors).
# Attention implementation: fastv* reads the attention weights the model returns, so it gets --attn-impl eager;
# fastv_rows* (the same criterion with its one attention row recomputed, eval/methods/attention.py FastVRows) runs on
# the model's default attention; the other ports compute what they need themselves.
# Logs: $E/tmp/<tag>.log (one line per started cell, errors, "CHAIN_DONE_<tag>" at the end) and the full output in
# $E/tmp/full/<tag>.log, with E = $GRIP_ROOT, else $E, else the current directory.
# The set builders (scripts/make_*_sets.py) write lane files whose lines call this script or chain_slurm3.sh.
E=${GRIP_ROOT:-${E:-$PWD}}
MODEL=$1; MPATH=$2; SPLIT=$3; OUT=$4; TAG=$5; shift 5
LOG=$E/tmp/$TAG.log
mkdir -p $E/tmp/full
FULL=$E/tmp/full/$TAG.log
cd "$(dirname "$0")/.."
{
for SPEC in "$@"; do
  M=${SPEC%%:*}; X=""; [ "$SPEC" != "$M" ] && X=${SPEC#*:}
  case $M in
    fastv_rows*) ;;                            # recomputed query row: no eager maps, model's default attention
    fastv*) X="$X --attn-impl eager";;         # official PyramidDrop / SparseVLM compute their own attention
  esac
  echo "=== $(date +%H:%M) $MODEL $M $X"
  echo "=== $(date +%F_%T) $MODEL $M $X" >> $FULL
  python -m eval.run --model $MODEL --model-path $MPATH --method $M --kpid both $X \
    --split $SPLIT --out $OUT --retry-errors 2>&1 | tee -a $FULL | grep --line-buffered -E "^\[run\]|Traceback|Error"
done
echo "CHAIN_DONE_$TAG"
} >> $LOG 2>&1
