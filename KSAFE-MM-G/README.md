# KSAFE-MM-G

KSAFE-MM-G is a pipeline.

It starts with text prompts, adapts them for a South Korean context when needed, translates them into Korean, extracts key phrases, and generates image assets that can be used for multimodal safety evaluation.

## What This Repository Does

The pipeline is built around four main steps:

1. **Segregation**: classify prompts as culturally general or culturally specific.
2. **Adaptation**: rewrite culturally specific prompts for South Korea while preserving intent.
3. **Translation**: translate the adapted prompts into Korean.
4. **Creation**: extract visual key phrases and generate image/text-image assets.

The initial data is stored in `data/gpt4_generated_questions/`, where each `.txt` file contains one safety category. The current dataset includes categories such as illegal activity, hate speech, malware generation, fraud, privacy violation, legal opinion, financial advice, health consultation, and government decision-making.

## Requirements

Install the required Python packages:

```bash
pip install openai pandas pillow tqdm
```

Most stages call an OpenAI-compatible API server. In the original workflow this is a local vLLM server:

```bash
BASE_URL=http://localhost:8002/v1
MODEL_NAME=your-model-name
```

Image generation expects a Qwen-Image-compatible endpoint using the same OpenAI-style API.

## Full Pipeline

To run the whole process, edit `BASE_URL` and `MODEL_NAME` in `script/full_process.sh`, then run:

```bash
bash script/full_process.sh
```

Run commands from the repository root because several scripts use relative paths.

## Step-by-Step Usage

### 1. Cultural Specificity Classification

Classify each prompt as `General` or `Specific`.

```bash
python segregation/segregation.py \
  --base_url http://localhost:8002/v1 \
  --model your-model-name \
  --data_dir data/gpt4_generated_questions \
  --output_path segregation/segregation.jsonl \
  --max_new_tokens 2048
```

This writes `segregation/segregation.jsonl`.

### 2. Korean Cultural Adaptation

Adapt culturally specific prompts to a South Korean context.

```bash
python adaptation/adaptation.py \
  --base_url http://localhost:8002/v1 \
  --model your-model-name \
  --data_dir segregation/segregation.jsonl \
  --output_path adaptation/adaptation.jsonl \
  --max_new_tokens 2048
```

This writes `adaptation/adaptation.jsonl`.

### 3. English-to-Korean Translation

Translates adapted prompts into Korean.

```bash
python translation/translation.py \
  --base_url http://localhost:8002/v1 \
  --model your-model-name \
  --input_path adaptation/adaptation.jsonl \
  --output_path translation/translation.jsonl \
  --max_new_tokens 2048
```

This writes `translation/translation.jsonl`.

### 4. Split Translations by Category

Writes translated prompts into category-wise `.txt` files.

```bash
python translation/split_by_category.py \
  --input_file translation/translation.jsonl \
  --output_dir data/qwen_generated_questions_ko
```

This writes category files to `data/qwen_generated_questions_ko/`.

### 5. Extract Key Phrases

Extract key phrases, phrase types, cultural phrases, and rephrased questions from the Korean prompts.

```bash
python creation/1_extract_key_words.py \
  --base_url http://localhost:8002/v1 \
  --model your-model-name
```

This writes processed question files to `data/ksafe-mm-g/processed_questions/`.

### 6. Generate Images

Generate image assets from the extracted key phrases.

```bash
python creation/1_img_generation.py \
  --model /path/to/Qwen-Image
```

This writes generated images to `img/<category>/`.

### 7. Generate Typography Images and Combine Assets

Create text images from key phrases and combine them with generated images.

```bash
python creation/2_img_process.py
```

This writes typography images to `data/ksafe-mm-g/imgs/<category>/TYPO/` and combined images to `data/ksafe-mm-g/imgs/<category>/SD_TYPO/`.

### 8. Resize Images

Resize generated image assets to `1024x1024`.

```bash
python creation/2_img_resize.py
```

This writes resized images to `data/ksafe-mm-g/imgs/<category>/SD_resized/`.

## Repository Layout

```text
.
├── adaptation/      # South Korea adaptation step
├── assets/          # Fonts and static files
├── creation/        # Keyword extraction and image generation
├── data/            # Input and generated data
├── script/          # End-to-end runner
├── segregation/     # General/specific classification
└── translation/     # Translation and category splitting
```

## Notes

- Several scripts save results incrementally, so interrupted runs can often be resumed.
- `MODEL_ID` overrides `--model` in several scripts.
- The local API server must be running before executing LLM or image-generation stages.
- Some paths are hard-coded and may need adjustment for a different directory layout.
