#!/bin/bash
GVHMR_ROOT_DIR="../GVHMR/outputs/demo_2"
TP_ROOT_DIR="../TennisProject/res_2"
HIGH_RES_DIR="../TennisProject/chopped_2"
LOG_DIR="./logs/label_handedness"
INPUT_DIR="./data/motion_lib_4"

mkdir -p $LOG_DIR

echo "STARTED OPERATION $(date)" > "$LOG_DIR/mylogs.txt"
: > "$LOG_DIR/pythonlogs.txt"

echo "" &> "$LOG_DIR/mylogs.txt"
echo "" &> "$LOG_DIR/pythonlogs.txt"
echo "" &> "$LOG_DIR/processed.txt"

count=0
failed=0
unknown=0
right=0
left=0

for DIR in "$INPUT_DIR"/*; do
    [ -d "$DIR" ] || continue
    if ! compgen -G "$DIR/mlib_part_*.pth" > /dev/null; then
        echo "$DIR skipped: no MotionLib part (incomplete/invalid extraction)" >> "$LOG_DIR/mylogs.txt"
        continue
    fi
    if [ "$count" -ge 350 ]; then
        break
    fi
    ((count++))
    FILE_NAME="$(basename "$DIR")"

    if [ -s "$DIR/handedness/handedness.json" ] && \
       [ -s "$DIR/handedness/diagnostics.npz" ] && \
       [ -s "$DIR/handedness/metrics.png" ]; then
        echo "$DIR already complete" >> "$LOG_DIR/mylogs.txt"
        continue
    fi

    printf "\n\n==========\n" >> "$LOG_DIR/mylogs.txt"
    printf "\n\n==========\n" >> "$LOG_DIR/pythonlogs.txt"
    echo "Started FILE_NAME $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"

    if PYTHONPATH=..:. python -u \
        uhc/utils/label_motion_handedness.py \
        --video "$DIR" \
        --gvhmr_dir "$GVHMR_ROOT_DIR" \
        --tp_dir "$TP_ROOT_DIR" \
        --higher_res_dir "$HIGH_RES_DIR" \
        --device cuda:0 \
        >> "$LOG_DIR/pythonlogs.txt" 2>&1; then
        # --verbose \
        echo "Ended FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
        echo "$FILE_NAME" >> "$LOG_DIR/processed.txt"

        mode=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["handedness"])' "$DIR/handedness/handedness.json")
        if [[ "$mode" == unknown ]]; then
            ((unknown++))
        elif [[ "$mode" == right ]]; then
            ((right++))
        elif [[ "$mode" == left ]]; then
            ((left++))
        fi
    else
        ((failed++))
        echo "Failed FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
    fi
done
echo "unknown: $unknown" >> "$LOG_DIR/mylogs.txt"
echo "right: $right" >> "$LOG_DIR/mylogs.txt"
echo "left: $left" >> "$LOG_DIR/mylogs.txt"
echo "Finished after $count clips ($failed failed) at $(date)" >> "$LOG_DIR/mylogs.txt"
[ "$failed" -eq 0 ]
