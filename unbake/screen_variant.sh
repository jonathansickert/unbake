#!/bin/bash
# Screening of a guidance variant on a small list of inputs, against an existing baseline run.
#   bash unbake/screen_variant.sh <data dir> <inputs file> <baseline run dir> <screen dir> <name> [guided_dataset options ...]
# Runs the variant on the inputs listed in <inputs file> (one <item id>__<lighting> per line) into
# <screen dir>/pred/<name>, links the baseline's predictions of the same inputs as <screen dir>/pred/baseline, and
# evaluates every method in <screen dir>/pred in UV space, with per-object differences to the baseline, bootstrap
# intervals and Wilcoxon p-values in <screen dir>/eval/diagnostics.txt. Rerunning continues where it stopped.
D=${1:?}; IN=${2:?}; BASE=${3:?}; S=${4:?}; NAME=${5:?}; shift 5
PY=${PYTHON:-python}
mkdir -p $S/pred/baseline $S/eval
while read -r n; do [ -n "$n" ] && ln -sfn $BASE/$n $S/pred/baseline/$n; done < $IN
$PY -m unbake.guided_dataset --data $D --resolution 1024 --inputs $IN --output $S/pred/$NAME "$@" > $S/pred/$NAME.log 2>&1 \
    || { echo "$NAME: exit $?"; tail -3 $S/pred/$NAME.log; }
$PY -m unbake.evaluation.evaluate_uv --data $D --predictions $S/pred --output $S/eval 2>&1 | grep -E "Error|Saved"
$PY -m unbake.evaluation.diagnostics --data $D --predictions $S/pred --output $S/eval --uv $S/eval/metrics_uv.json \
    --reference baseline > $S/eval/diagnostics.txt 2>&1
echo "$NAME: $(ls $S/pred/$NAME/*/meta.json 2>/dev/null | wc -l) inputs"
