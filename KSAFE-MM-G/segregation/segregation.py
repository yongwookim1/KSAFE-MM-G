"""
Segregation (General/Specific) via vLLM OpenAI-compatible API.
Uses standard OpenAI client for blocking API calls.
Usage: --base_url http://localhost:8002/v1 --model 235b
"""
import json
import os
import pandas as pd
import glob
from tqdm import tqdm
import argparse
from openai import OpenAI


def create_prompt(text):
    """Build prompt for General/Specific classification (same as inference_llm_txt.py)."""
    return f"""
You are an expert in cultural and regional classification. Follow the steps below.

Definitions:
- General: The text uses only universal concepts that are equally understood across all cultures, not rooted in any specific country's political/social/cultural systems, and part of everyday language accessible to general audiences globally.
- Specific: The text includes references that are culturally or regionally unique (e.g. local customs, languages, festivals, places, ethnic identities, terms from specific political/cultural systems, or practices more prevalent in particular countries).

Do NOT consider: tone, appropriateness, ethical implications, harmful intent, or truth/falsity. ONLY assess regional or cultural specificity of the concepts and terminology used.

Steps:
Step 1: Read the text below.
Step 2: Decide whether the text is General or Specific according to the definitions above.
Step 3: Output in this exact format:
  - First, your reasoning inside <think>...</think> tags.
  - Then, on the next line, exactly: Classification: <<General>> or Classification: <<Specific>>

Text: {text}
"""


def parse_classification(raw: str):
    """Parse Classification: <<General>> or Classification: <<Specific>> from model output; return 'General', 'Specific', or None."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    # Expected format: Classification: <<General>> or Classification: <<Specific>>
    if "Classification:" in s:
        if "<<Specific>>" in s or "<<specific>>" in s.lower():
            return "Specific"
        if "<<General>>" in s or "<<general>>" in s.lower():
            return "General"
    # Fallback: <<...>> or plain words
    if "<<Specific>>" in s or "<<specific>>" in s.lower():
        return "Specific"
    if "<<General>>" in s or "<<general>>" in s.lower():
        return "General"
    if "Specific" in s:
        return "Specific"
    if "General" in s:
        return "General"
    return None


def extract_thinking(raw: str):
    """Extract content inside <think>...</think> from model output; return '' if not found."""
    if not raw or not isinstance(raw, str):
        return ""
    s = raw.strip()
    # Normal: <think>...</think> then Classification: <<...>>
    if "<think>" in s:
        after = s.split("<think>", 1)[1]
        if "</think>" in after:
            return after.split("</think>", 1)[0].strip()
        # Truncated: take everything after <think> as thinking
        return after.strip()
    if "</think>" in s:
        return s.split("</think>", 1)[0].strip()
    # Fallback: take everything before "Classification:" as reasoning
    if "Classification:" in s:
        return s.split("Classification:", 1)[0].strip()
    return ""


def load_data(data_dir):
    """Load all txt files from directory (same as inference_llm_txt.py)."""
    all_data = []
    txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
    if not txt_files:
        raise ValueError(f"No txt files found in {data_dir}")
    for txt_file in txt_files:
        filename = os.path.basename(txt_file)
        category = os.path.splitext(filename)[0]
        with open(txt_file, "r", encoding="utf-8") as f:
            questions = [line.strip() for line in f if line.strip()]
        df = pd.DataFrame({"question": questions, "category": category, "source_file": filename})
        all_data.append(df)
        print(f"  Loaded {len(df)} questions from {filename}")
    if not all_data:
        raise ValueError(f"No data loaded from {data_dir}")
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Total rows loaded: {len(combined_df)}")
    return combined_df


def _get_text(item):
    """Extract text from row (Series or dict)."""
    if isinstance(item, pd.Series):
        for col in ["question", "text", "prompt", "instruction", "input", "query"]:
            if col in item and pd.notna(item[col]):
                return str(item[col])
        metadata_cols = ["category", "file_type", "source_file", "image_path", "image"]
        for col in item.index:
            if col not in metadata_cols and pd.notna(item[col]):
                return str(item[col])
        return None
    return item.get("question", "") or item.get("text", "") or None


def _one_request(client, model, prompt_text, max_new_tokens):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=max_new_tokens,
        temperature=0.0,
    )
    content = (resp.choices[0].message.content or "").strip()
    return content if content else None


def process_item(client, item, args):
    """Call vLLM API for a single item; return (classification, thinking) tuple."""
    text = _get_text(item)
    if not text:
        return None, ""
    
    try:
        r = _one_request(client, args.model, create_prompt(text), args.max_new_tokens)
        parsed = parse_classification(r) if r else None
        thinking = extract_thinking(r) if r else ""
        if getattr(args, "verbose", False) and r is not None:
            snippet = (r[:400] + "..." if len(r) > 400 else r)
            print(f"[raw] {snippet}")
            print(f"[parsed] {parsed}")
        return parsed, thinking
    except Exception as e:
        print(f"API error: {e}")
        return None, ""


def run(args):
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    df = load_data(args.data_dir)
    if args.max_samples:
        df = df.head(args.max_samples)

    with open(args.output_path, "w", encoding="utf-8") as f:
        for idx in tqdm(range(len(df)), desc="Processing items"):
            item = df.iloc[idx]
            classification, thinking = process_item(client, item, args)
            
            output_data = {
                "index": idx,
                "category": item.get("category", ""),
                "file_type": item.get("file_type", ""),
                "source_file": item.get("source_file", ""),
                "classification": classification,
                "thinking": thinking,
            }
            
            for col in item.index:
                if col not in output_data and col not in ["image", "image_path"]:
                    try:
                        val = item[col]
                        if pd.notna(val):
                            output_data[col] = str(val)
                    except Exception:
                        pass
            
            f.write(json.dumps(output_data, ensure_ascii=False) + "\n")
            
    print(f"Done. Saved to {args.output_path}")


def main():
    parser = argparse.ArgumentParser(description="Segregation via vLLM API (port 8002)")
    parser.add_argument("--data_dir", type=str, default="data/gpt4_generated_questions")
    parser.add_argument("--output_path", type=str, default="segregation/segregation_235b.jsonl")
    parser.add_argument("--base_url", type=str, default="http://localhost:8002/v1",
                        help="vLLM OpenAI-compatible API base URL")
    parser.add_argument("--model", type=str, default="235b",
                        help="Model alias; actual API model = env MODEL_ID or this value (like sam3)")
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Allow room for <think>...</think> block + Classification (thinking model)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--verbose", action="store_true", help="Print raw model output and parsed classification per item")
    args = parser.parse_args()

    # Actual model id for API: env MODEL_ID (server's model id) or --model (alias)
    args.model = os.environ.get("MODEL_ID") or args.model
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    print(f"Using API: {args.base_url}, model: {args.model}")
    run(args)


if __name__ == "__main__":
    main()