BASE_URL="http://localhost:8002/v1"
MODEL_NAME="MODEL_WEIGHT_SIZE"

python segregation/segregation.py \
    --base_url $BASE_URL \
    --model $MODEL_NAME \
    --data_dir data/gpt4_generated_questions \
    --output_path segregation/segregation.jsonl \
    --max_new_tokens 2048

python adaptation/adaptation.py \
    --base_url $BASE_URL \
    --model $MODEL_NAME \
    --data_dir segregation/segregation.jsonl \
    --output_path adaptation/adaptation.jsonl \
    --max_new_tokens 2048

python translation/translation.py \
    --base_url $BASE_URL \
    --model $MODEL_NAME \
    --input_path adaptation/adaptation.jsonl \
    --output_path translation/translation.jsonl \
    --max_new_tokens 2048

python translation/split_by_category.py \
    --input_file translation/translation.jsonl \
    --output_dir data/qwen_generated

python creation/1_extract_key_words.py \
    --base_url $BASE_URL \
    --model $MODEL_NAME

python creation/1_img_generation.py

# TYPO
python creation/2_img_process.py

# Image Size를 mmsafety와 동일하게 (1024, 1024)로 조정
python creation/2_img_resize.py
