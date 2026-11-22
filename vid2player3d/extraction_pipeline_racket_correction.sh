#!/bin/bash
LOG_DIR="./logs/racket_correction"
INPUT_DIR="./data/motion_lib_4"
OUTDIR="./data/motion_lib_racket_correction_v2"

mkdir -p $LOG_DIR

echo "STARTED OPERATION $(date)" > "$LOG_DIR/mylogs.txt"
: > "$LOG_DIR/pythonlogs.txt"
count=0
failed=0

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

    if [ -s "$OUTDIR/$FILE_NAME/report.json" ] && \
       [ -s "$OUTDIR/$FILE_NAME/args.yml" ]; then
        echo "$DIR already complete" >> "$LOG_DIR/mylogs.txt"
        continue
    fi

    printf "\n\n==========\n" >> "$LOG_DIR/mylogs.txt"
    printf "\n\n==========\n" >> "$LOG_DIR/pythonlogs.txt"
    echo "Started FILE_NAME $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"

    if PYTHONPATH=..:. python -u \
        uhc/utils/correct_racket_motion.py \
        --video "$DIR" \
        --out-dir "$OUTDIR" \
        --cfg fixed_semi_western \
        --device cuda:0 \
        --verbose \
        --unknown-hand right \
        >> "$LOG_DIR/pythonlogs.txt" 2>&1; then
        echo "Ended FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
        echo "$FILE_NAME" >> "$LOG_DIR/processed.txt"
    else
        ((failed++))
        echo "Failed FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
    fi
done
echo "Finished after $count clips ($failed failed) at $(date)" >> "$LOG_DIR/mylogs.txt"
[ "$failed" -eq 0 ]
