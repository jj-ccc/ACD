#!/bin/bash

export CUDA_VISIBLE_DEVICES=2
source ~/anaconda3/etc/profile.d/conda.sh
conda activate clearsight


MODEL_PATH="./checkpoints/llava-v1.5-7b"
QUESTION_FILE="./CHAIR-eval/data/chair-500.jsonl"
IMAGE_FOLDER="./CHAIR-eval/data//image"
OUTPUT_FILE="./inference_chair_cs/res_chair_acd.jsonl"


CD_ALPHA=0.15
NOISE_STEP=800
ACD_METHOD="temperature_scaled"

TEMPERATURE=0.2
TOP_P=0.9
NUM_BEAMS=1
CONV_MODE="vicuna_v1"

mkdir -p ./outputs/inference_chair
mkdir -p logs_chair


python ./visaug/inference_chair/infer_model_vqa_chair.py \
    --model-path $MODEL_PATH \
    --question-file $QUESTION_FILE \
    --image-folder $IMAGE_FOLDER \
    --answers-file $OUTPUT_FILE \
    --conv-mode $CONV_MODE \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --num_beams $NUM_BEAMS \
    --num-chunks 1 \
    --chunk-idx 0 \
    --use_cd \
    --acd_method $ACD_METHOD \
    --cd_alpha $CD_ALPHA \
    --cd_beta 0.1 \
    --noise_step $NOISE_STEP 2>&1 | tee logs_chair/chair_temperature_scaled_improved_$(date +%Y%m%d_%H%M%S).log

