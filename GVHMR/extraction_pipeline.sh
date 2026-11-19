#!/bin/bash

mkdir -p logs
# GVHMR data extraction
INPUT_DIR="../TennisProject/res_2"
HIGHER_RES_DIR="../TennisProject/chopped_2"
OUTPUT_DIR="outputs/demo_2"
echo "STARTED OPERATION $(date)" &>> logs/mylogs.txt
count=0
new=0

echo "" &> logs/mylogs.txt
echo "" &> logs/pythonlogs.txt
echo "" &> logs/processed.txt

for FILE in "$INPUT_DIR"/*.mp4; do
    FILE_NAME="${FILE##*/}"
    basename="$(basename "$FILE" .mp4)"
    basename=${basename#0-}

    ((count++))
    if [ "$count" -ge 300 ]; then
        echo reached limit. &>> logs/mylogs.txt
        break;
    fi

    if [ -s "$OUTPUT_DIR/$basename/${basename}_amass.pkl" ]; then
        echo already processed $FILE_NAME &>> logs/mylogs.txt
        continue;
    fi
    ((new++))

    printf "\n\n" &>> logs/mylogs.txt
    printf "\n\n\n\n====================\n" &>> logs/pythonlogs.txt

    CSV_PATH="$INPUT_DIR"/"${basename}".csv
    INPUT_VIDEO="$HIGHER_RES_DIR"/"${basename}".mp4
    TEMP_DIR=inputs/demo/"${basename}".mp4

    end_frame=$(python -c "import pandas as pd; df = pd.read_csv(\""$CSV_PATH"\"); print(df.loc[:,\"global_frame\"].iloc[-1] - 3)") &>> logs/mylogs.txt
    start_frame=$(python -c "import pandas as pd; df = pd.read_csv(\""$CSV_PATH"\"); print(df.loc[0,\"global_frame\"] + 3)") &>> logs/mylogs.txt

    echo "$(date): Started FIle_NAME: $FILE_NAME - CSV_PATH: $CSV_PATH - INPUT_VIDEO: $INPUT_VIDEO - start_frame: $start_frame - end_frame: $end_frame" &>> logs/mylogs.txt

    cp "$INPUT_VIDEO" "$TEMP_DIR"
    TQDM_DISABLE=1 PYTHONPATH="$CONDA_PREFIX/lib/python3.10/site-packages:..:." python -u tools/demo/demo_amass.py \
        --video "$TEMP_DIR" \
        --output_root "$OUTPUT_DIR/" \
        --start_frame $start_frame \
        --end_frame $end_frame \
        --save_amass &>> logs/pythonlogs.txt # remove verbose!
    
    if [ $? -ne 0 ]; then
        echo "Failed FIle $FILE_NAME at $(date)" &>> logs/mylogs.txt
    else
        echo "$FILE_NAME" >> logs/processed.txt
        echo "Ended FIle $FILE_NAME at $(date)" &>> logs/mylogs.txt
    fi

    rm "$TEMP_DIR"
done
echo "Finished operation after processing $count file(s) at $(date) with $new new files" &>> logs/mylogs.txt
