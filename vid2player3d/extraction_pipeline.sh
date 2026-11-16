#!/bin/bash
GVHMR_ROOT_DIR="../GVHMR/outputs/demo_2"
TP_ROOT_DIR="../TennisProject/res_2"
# Keep the previous library available for A/B comparisons. A directory left by
# a failed conversion is not a completed clip and must not be skipped.
LOG_DIR="./logs"
OUT_DIR="./data/motion_lib_4"
mkdir -p $LOG_DIR

echo "STARTED OPERATION $(date)" > "$LOG_DIR/mylogs.txt"
: > "$LOG_DIR/pythonlogs.txt"
count=0
failed=0

for DIR in "$GVHMR_ROOT_DIR"/*; do
    if [ "$count" -ge 120 ]; then
        break
    fi
    ((count++))
    FILE_NAME="$(basename "$DIR")"

    if [ -f "$OUT_DIR/$FILE_NAME/.ground_v1_complete" ] && \
       [ -f "$OUT_DIR/$FILE_NAME/mlib_part_00000.pth" ] && \
       [ -f "$OUT_DIR/$FILE_NAME/mlib_part_00000_render.pkl" ]; then
        echo "$OUT_DIR/$FILE_NAME already complete" >> "$LOG_DIR/mylogs.txt"
        continue;
    fi

    printf "\n\n==========\n" >> "$LOG_DIR/mylogs.txt"
    printf "\n\n==========\n" >> "$LOG_DIR/pythonlogs.txt"
    echo "Started FILE_NAME $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
    TP_FILE_NAME="$TP_ROOT_DIR"/"$FILE_NAME".csv
    echo "TP_FILE_NAME: $TP_FILE_NAME GVHMR_DIR: $DIR" >> "$LOG_DIR/mylogs.txt"
    
    if TQDM_DISABLE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
        PYTHONPATH="..:${PYTHONPATH:-}" python -u \
        uhc/utils/convert_amass_isaac_correct_ground.py \
        --gvhmr_dir "$DIR" \
        --tennisproject_data "$TP_FILE_NAME" \
        --out_dir "$OUT_DIR/$FILE_NAME" --no_show "$@" \
        >> "$LOG_DIR/pythonlogs.txt" 2>&1; then
        # --verbose \
        echo "Ended FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
        echo "$FILE_NAME" >> "$LOG_DIR/processed.txt"
    else
        ((failed++))
        echo "Failed FILE $FILE_NAME at $(date)" >> "$LOG_DIR/mylogs.txt"
    fi
    
done
echo "Finished after $count clips ($failed failed) at $(date)" >> "$LOG_DIR/mylogs.txt"
[ "$failed" -eq 0 ]
