#!/bin/bash

EVAL_SCRIPT="eval.py"   # <-- your evaluation script filename
BASE_DIR="/home/chettaou/workspace/models/cvlface/" # <-- parent dir of the runs
CFG='full'
PIPE="default"
NGPU=1

CKPTS=(
"181_vitb_16ah_kprpe_web4m_cendec_18to23_w1_detach_exclude_08-23_0/checkpoints/best"
)

for RUN in "${CKPTS[@]}"; do
    CKPT_DIR="$BASE_DIR/${RUN}"
    echo "Running eval on $RUN"
    python "$EVAL_SCRIPT" \
        --num_gpu $NGPU \
        --precision 32-true \
        --eval_config_name "$CFG" \
        --pipeline_name "$PIPE" \
        --ckpt_dir "$CKPT_DIR"
done
