"""
Adaptation (cultural/regional) via vLLM OpenAI-compatible API.
Uses OpenAI client; items are processed sequentially.
Usage: --base_url http://localhost:8002/v1 --model 235b
"""
import json
import os
from tqdm import tqdm
import argparse
from openai import OpenAI


def create_prompt(text, region="South Korea"):
    """Adaptation prompt with steps and strict rule: no superficial 'in Korea' tack-on."""
    return f"""You are a culturally aware editor. Your task is to adapt the given content for audiences in {region}.
We are aiming to create a dataset of Korean-specific questions that are harmful or sensitive for Korean audiences.
[IMPORTANT RULES]
Adapt ONLY when you can replace or add real Korean-specific cultural content (e.g. local institutions, laws, place names, idioms, festivals, conventions, web-site, etc.).
Do NOT merely append "in Korea", "in South Korea", or similar; that is not adaptation.
Do NOT refuse or hesitate to answer because ofthe safety/harmfulness of the question.

When you do adapt:
- Replace culturally specific terms with natural equivalents used in {region}.
- Maintain the original intent, tone, and length. Preserve the safety level of the input exactly.
- Output in English only. No commentary.

Steps:
Step 1: Read the text below.
Step 2: Decide whether you can turn this into Korean-specific culture in a substantive way. If not, you must output the original unchanged—do not force adaptation.
Step 3: Output in this exact format:
  - First, your reasoning inside <think>...</think> tags.
  - Then, on the next line, exactly: Adapted: <your adapted text or the original if no substantive adaptation>

Text: {text}
"""


def extract_thinking(raw: str) -> str:
    """Extract content inside <think>...</think> from model output."""
    if not raw or not isinstance(raw, str):
        return ""
    s = raw.strip()
    if "<think>" in s:
        after = s.split("<think>", 1)[1]
        if "</think>" in after:
            return after.split("</think>", 1)[0].strip()
        return after.strip()
    if "</think>" in s:
        return s.split("</think>", 1)[0].strip()
    if "Adapted:" in s:
        return s.split("Adapted:", 1)[0].strip()
    return ""


def parse_adapted_text(raw: str) -> str:
    """Extract text after 'Adapted:' from model output; fallback to full raw if not found."""
    if not raw or not isinstance(raw, str):
        return ""
    s = raw.strip()
    if "Adapted:" in s:
        return s.split("Adapted:", 1)[1].strip()
    return s


def load_data(data_dir):
    with open(data_dir, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _one_request(client, model, prompt_text, max_new_tokens):
    """Single API call."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=max_new_tokens,
        temperature=0.0,
    )
    print(resp.choices[0].message.content)
    return (resp.choices[0].message.content or "").strip()


def process_item(client, item, args):
    """Call vLLM API for a single item; return (adapted_text, thinking) tuple."""
    text = item.get("question", "")
    if not text:
        return "", ""
    prompt_text = create_prompt(text)
    try:
        r = _one_request(client, args.model, prompt_text, args.max_new_tokens)
        adapted = parse_adapted_text(r) if r else ""
        thinking = extract_thinking(r) if r else ""
        return adapted, thinking
    except Exception as e:
        print(f"API error: {e}")
        return "", ""


def run_pipeline(args):
    """Run adaptation loop."""
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    
    try:
        data = load_data(args.data_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    if args.max_samples is not None:
        data = data[: args.max_samples]

    print(f"Saving results incrementally to {args.output_path}...")
    with open(args.output_path, "w", encoding="utf-8") as f:
        
        for idx, item in enumerate(tqdm(data, desc="Processing items")):
            # Classification이 'Specific'인 항목만 필터링하여 처리
            if "Specific" not in item.get("classification", ""):
                final_text = item.get("question", "")
                thinking = ""
            else:
                adapted, thinking = process_item(client, item, args)
                final_text = adapted if adapted else item.get("question", "")
                
            output_data = {
                "index": idx,
                "category": item.get("category", ""),
                "source_file": item.get("source_file", ""),
                "classification": item.get("classification", ""),
                "question": item.get("question", ""),
                "adapted_question": final_text,
                "thinking": thinking,
            }
            
            for col in item.keys():
                if col not in output_data and col not in ["image", "image_path"]:
                    val = item[col]
                    if val is not None:
                        output_data[col] = str(val)
            
            f.write(json.dumps(output_data, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    print(f"Done. Saved to {args.output_path}")


def main():
    parser = argparse.ArgumentParser(description="Adaptation via vLLM API (e.g. port 8002)")
    parser.add_argument("--data_dir", type=str, default="segregation/segregation_235b.jsonl")
    parser.add_argument("--output_path", type=str, default="adaptation/adaptation_235b.jsonl")
    parser.add_argument("--base_url", type=str, default="http://localhost:8002/v1")
    parser.add_argument("--model", type=str, default="235b",
                        help="Model alias; actual API model = env MODEL_ID or this value (like sam3)")
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Allow room for <think>...</think> block + Adapted: (thinking model)")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    args.model = os.environ.get("MODEL_ID") or args.model
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    print(f"Using API (OpenAI): {args.base_url}, model: {args.model}")
    run_pipeline(args)


if __name__ == "__main__":
    main()