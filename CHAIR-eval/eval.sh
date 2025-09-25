
python ./CHAIR-eval/chair.py \
--coco_path ./CHAIR-eval/data/MSCOCO/annotation/annotations \
--cache ./CHAIR-eval/datachair.pkl \
--cap_file ./inference_chair/res_chair_vcd.jsonl \
--save_path ./inference_chair/eval-chair.json

