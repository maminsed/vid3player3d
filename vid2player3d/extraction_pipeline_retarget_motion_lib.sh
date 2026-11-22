#!/bin/bash
INPUT_DIR="data/motion_lib_racket_correction_v2"
OUT_DIR="data/motion_lib_retarget_v2"
LOG_DIR=logs/retarget
mkdir -p "$LOG_DIR/"

echo "STARTED OPERATION $(date)" &> "$LOG_DIR/mylogs.txt"
echo "" &> "$LOG_DIR/pythonlogs.txt"
echo "" &> "$LOG_DIR/processed.txt"
count=0
failed=0

for DIR in "$INPUT_DIR"/*; do
    [ -d "$DIR" ] || continue
    # Failed corrections publish diagnostics without a usable motion library.
    compgen -G "$DIR/mlib_part_*.pth" > /dev/null || continue
    ((count++))
    FILE_NAME="$(basename "$DIR")"

    if [ -e "$OUT_DIR/$FILE_NAME" ]; then
        echo "$OUT_DIR/$FILE_NAME" already exists &>> "$LOG_DIR/mylogs.txt"
        continue;
    fi

    printf "\n\n==========\n" &>> "$LOG_DIR/mylogs.txt"
    printf "\n\n==========\n" &>> "$LOG_DIR/pythonlogs.txt"
    echo "Started FILE_NAME $FILE_NAME at $(date)" &>> "$LOG_DIR/mylogs.txt"
    
    if [ "$count" -gt 10 ]; then
        python -u uhc/utils/retarget_motion_lib.py \
            --input_dir "$DIR" \
            --out_dir "$OUT_DIR/$FILE_NAME" \
            --device cuda:0 \
            --cfg djokovic_published_v1 \
            &>> "$LOG_DIR/pythonlogs.txt"
    else
        python -u uhc/utils/retarget_motion_lib.py \
            --input_dir "$DIR" \
            --out_dir "$OUT_DIR/$FILE_NAME" \
            --device cuda:0 \
            --cfg djokovic_published_v1 \
            --verbose \
            &>> "$LOG_DIR/pythonlogs.txt"
    fi

    if [ $? -ne 0 ]; then
        ((failed++))
        echo "Failed FIle $FILE_NAME at $(date)" &>> "$LOG_DIR/mylogs.txt"
    else
        echo "Ended FIle $FILE_NAME at $(date)" &>> "$LOG_DIR/mylogs.txt"
        echo $FILE_NAME &>> "$LOG_DIR/processed.txt"
    fi
    
    # if [ "$count" -gt 110 ]; then
    #     break;
    # fi

done
echo "Finished operation after processing $count file(s) at $(date)" &>> "$LOG_DIR/mylogs.txt"
[ "$failed" -eq 0 ]
