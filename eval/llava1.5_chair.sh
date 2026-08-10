export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="./checkpoints/llava-v1.5-7b"
QUESTION_FILE="./CHAIR-eval/data/chair-500.jsonl"
IMAGE_FOLDER="./CHAIR-eval/data/image"
OUTPUT_FILE="./inference_chair_cs/res_chair_vcd.jsonl"

cd_alpha=${5:-1}
cd_beta=${6:-0.2}
noise_step=${7:-500}


python ./eval/object_hallucination_vqa_llava_chair.py \
--model-path $MODEL_PATH \
--question-file $QUESTION_FILE \
--image-folder $IMAGE_FOLDER \
--answers-file $OUTPUT_FILE \
--use_cd \
--cd_alpha $cd_alpha \
--cd_beta $cd_beta \
--noise_step $noise_step \




