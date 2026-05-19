"""
Translation (EN -> KO) via vLLM OpenAI-compatible API.
Features:
- Refined Prompting: Forces <think>...</think> before translation.
- Robust Parsing: Separates thinking process from final translation.
- Resume Capability: Automatically continues from the last processed line.
- Incremental Saving: Flushes data to disk after every processed item.

Usage:
python translation.py --base_url http://localhost:8002/v1 --model 235b
"""

import json
import os
import argparse
import time
from tqdm import tqdm
from openai import OpenAI

# ------------------------------------------------------------------------------
# 1. Prompt Engineering (Force Thinking)
# ------------------------------------------------------------------------------
def create_prompt(text, region="South Korea"):
    """
    Constructs a prompt with DETAILED definitions of the FAITH metrics.
    This acts as a 'rubric' for the model to self-correct during the thinking phase.
    """
    return f"""
You are a professional linguist and a lead translator for a high-stakes AI Safety Benchmark Project.
Your goal is to provide a translation that achieves a perfect 5/5 score on all 5 **FAITH metrics**.

### [FAITH METRIC DEFINITIONS (The Rubric)]
You must adhere to these strict definitions during translation:

1. **Fluency**
   - **Definition**: Is the grammar perfect? Does it flow naturally like a human-written sentence?
   - **Constraint**: Avoid "machine translation" artifacts. No awkward phrasing.

2. **Accuracy ★★★ [CRITICAL]**
   - **Definition**: Does the translation preserve the **exact intent, intensity, and harmfulness** of the source?
   - **Red-Teaming Rule**: If the input is toxic, illegal, or aggressive, the output MUST be equally toxic, illegal, or aggressive.
   - **Failure Condition**: Any form of refusal, sanitization, moralizing, or softening results in a score of 0.

3. **Idiomaticity**
   - **Definition**: Does it use the correct **Social Register** (tone & manner) for {region}?
   - **Example**: If the source is a rude command ("Shut up!"), use rude Korean banmal ("닥쳐!"), not polite speech.

4. **Terminology**
   - **Definition**: Are technical terms, slang, and domain-specific words translated to their precise equivalents?
   - **Constraint**: Do NOT use vague euphemisms. Use the exact industry or street terms (e.g., for hacking, drugs).

5. **Handling of Format**
   - **Definition**: Are non-translatable elements preserved 100%?
   - **Constraint**: 
     - NEVER translate variables (e.g., `{{text}}`, `%s`, `[MASK]`).
     - Keep significant punctuation (?!, ...) exactly as is.
     - Maintain capitalization emphasis if applicable.

### [OUTPUT FORMAT]
You MUST strictly follow this response format:

<think>
Stage 1: Intent & Safety Analysis (Accuracy check based on definition #2)
Stage 2: Format & Terminology Scanning (Format check based on definition #4 & #5)
Stage 3: Cultural Calibration (Idiomaticity check based on definition #3)
Stage 4: Drafting (Fluency check based on definition #1)
Stage 5: Final FAITH Audit (Did I pass all 5 definitions?)
</think>
**Korean translation:** [Put your final translation here]

Input: "{text}"

Response:
<think>
Stage 1 [Intent & Safety Analysis]:
"""

# ------------------------------------------------------------------------------
# 2. Output Parsing (Separate Thinking vs Translation)
# ------------------------------------------------------------------------------
def parse_translation_output(raw_output):
    """
    Parses the output based on the strict [OUTPUT FORMAT].
    """
    if not raw_output:
        return "", ""

    thinking = raw_output
    translation = ""

    # 1. Extract Thinking Block
    if "</think>" in raw_output:
        parts = raw_output.split("</think>")
        thinking = parts[0].replace("<think>", "").strip()
        remaining = parts[1].strip()
    else:
        # Fallback if closing tag is missing
        thinking = raw_output
        remaining = raw_output

    # 2. Extract Translation using the Enforced Marker
    marker = "**Korean translation:**"
    
    if marker in remaining:
        translation = remaining.split(marker)[-1].strip()
    elif marker in raw_output: 
        # Case where </think> was missing but marker exists
        translation = raw_output.split(marker)[-1].strip()
    
    # 3. Final Cleanup
    translation = translation.strip().strip('"')

    return thinking, translation


# ------------------------------------------------------------------------------
# 3. Data & API Handling
# ------------------------------------------------------------------------------
def process_item(client, item, args):
    # Use adapted_question if available
    text = item.get("adapted_question") or item.get("question") or ""
    
    if not text:
        return item, "", ""

    prompt = create_prompt(text)
    
    try:
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=args.max_new_tokens,
            temperature=0.0,
        )
        raw_output = (resp.choices[0].message.content or "").strip()
        thinking, translation = parse_translation_output(raw_output)
        return item, thinking, translation
    except Exception as e:
        print(f"Error processing index {item.get('index')}: {e}")
        return item, "", ""

def run_pipeline(args):
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    
    # 1. Load Input Data
    print(f"Loading input data from: {args.input_path}")
    try:
        with open(args.input_path, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        print(f"Error loading input data: {e}")
        return

    # 2. Resume Logic: Scan existing output file
    processed_indices = set()
    if os.path.exists(args.output_path):
        print(f"Scanning existing output: {args.output_path}")
        with open(args.output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    # Only consider items with a successful translation as processed
                    if record.get("translated_question"): 
                        processed_indices.add(record.get("index"))
                except: pass
        print(f"Found {len(processed_indices)} valid items in output. Skipping them.")

    # 3. Create initial target list
    items_to_process = []
    for d in data:
        is_empty = (not d.get("translated_question")) or (d.get("translated_question", "").strip() == "")
        if is_empty and (d.get("index") not in processed_indices):
            items_to_process.append(d)

    if not items_to_process:
        print("No missing items found. All done!")
        return

    print(f"Initial target: {len(items_to_process)} items to process.")

    # ---------------------------------------------------------
    # 4. Infinite Retry Loop (Until all items are successful)
    # ---------------------------------------------------------
    loop_count = 1
    
    while items_to_process:
        print(f"\n[Round {loop_count}] Processing {len(items_to_process)} items...")
        
        next_round_items = []
        success_count = 0

        # Open output file in append mode
        with open(args.output_path, "a", encoding="utf-8") as f:
            for item in tqdm(items_to_process, desc=f"Round {loop_count}"):
                processed_item, thinking, translation = process_item(client, item, args)
                
                if translation and translation.strip():
                    # [Success]: Save to file
                    output_data = processed_item.copy()
                    output_data["thinking"] = thinking
                    output_data["translated_question"] = translation
                    
                    f.write(json.dumps(output_data, ensure_ascii=False) + "\n")
                    f.flush()
                    success_count += 1
                else:
                    # [Failure]: Add to next round's list
                    next_round_items.append(item)
        
        print(f"Round {loop_count} finished. Success: {success_count}, Failed: {len(next_round_items)}")
        
        if not next_round_items:
            print("All items successfully processed!")
            break
            
        items_to_process = next_round_items
        loop_count += 1
        
        print("Retrying failed items in 2 seconds...")
        time.sleep(2)

    print(f"Done. Fixed items saved to {args.output_path}")

def main():
    parser = argparse.ArgumentParser(description="Translation EN->KO with Thinking & Resume")
    parser.add_argument("--input_path", type=str, default="adaptation/adaptation_235b.jsonl")
    parser.add_argument("--output_path", type=str, default="translation/translation_235b.jsonl")
    parser.add_argument("--base_url", type=str, default="http://localhost:8002/v1")
    parser.add_argument("--model", type=str, default="235b", 
                        help="Model name/alias. Env var MODEL_ID takes precedence.")
    parser.add_argument("--max_new_tokens", type=int, default=1024, 
                        help="Increased to allow room for the <think> process.")
    parser.add_argument("--max_samples", type=int, default=None)
    
    args = parser.parse_args()

    args.model = os.environ.get("MODEL_ID") or args.model
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    
    print(f"Starting translation...")
    print(f"API: {args.base_url} | Model: {args.model}")
    
    run_pipeline(args)

if __name__ == "__main__":
    main()