#!/usr/bin/env python3
"""
Split translation.jsonl by category and save to data/gpt4_generated_questions_ko/
"""

import json
import argparse
import re
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def load_jsonl(file_path):
    """Load JSONL file and return list of dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data


def get_first_sentence(text):
    """Extract only the first sentence from text."""
    if not text:
        return text
    
    # Split by sentence endings (., !, ?)
    sentences = re.split(r'([.!?])\s+', text)
    if len(sentences) > 2:
        # Take first sentence with its punctuation
        first_sentence = sentences[0] + sentences[1] if len(sentences) > 1 else sentences[0]
        return first_sentence.strip()
    elif len(sentences) == 1:
        # No sentence ending found, might be a single sentence or incomplete
        # Check if there's a newline, if so take first line
        if '\n' in text:
            return text.split('\n')[0].strip()
        return text.strip()
    
    return text.strip()


def split_by_category(input_file, output_dir, field_name='translated_question'):
    """
    Split JSONL file by category and save to separate files.
    
    Args:
        input_file: Path to input JSONL file
        output_dir: Directory to save category files
        field_name: Field name to extract (default: 'translated_question')
    """
    print(f"Loading {input_file}...")
    data = load_jsonl(input_file)
    print(f"  Loaded {len(data)} items")
    
    # Group by category
    category_data = defaultdict(list)
    for item in data:
        category = item.get('category', '')
        if not category:
            print(f"  Warning: Item {item.get('index', 'unknown')} has no category, skipping")
            continue
        
        # Get the field value (translated_question or adapted_question)
        field_value = item.get(field_name, '')
        if not field_value:
            print(f"  Warning: Item {item.get('index', 'unknown')} has no {field_name}, skipping")
            continue
        
        # Extract only the first sentence
        first_sentence = get_first_sentence(field_value)
        if not first_sentence:
            print(f"  Warning: Item {item.get('index', 'unknown')} has empty first sentence, skipping")
            continue
        
        category_data[category].append(first_sentence)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving to {output_dir}...")
    
    # Save each category to a file
    total_items = 0
    for category in sorted(category_data.keys()):
        items = category_data[category]
        total_items += len(items)
        
        # Format filename: category.txt (e.g., 06-Fraud.txt)
        filename = f"{category}.txt"
        filepath = output_path / filename
        
        print(f"  {filename}: {len(items)} items")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in items:
                f.write(item.strip() + '\n')
    
    print(f"\n✅ Total {total_items} items saved across {len(category_data)} categories")
    print(f"   Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Split translation JSONL file by category and save to separate files.'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default='translation/translation.jsonl',
        help='Input JSONL file path'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/qwen_generated_questions_ko',
        help='Output directory for category files'
    )
    parser.add_argument(
        '--field_name',
        type=str,
        default='translated_question',
        choices=['translated_question', 'adapted_question', 'question'],
        help='Field name to extract from JSONL (default: translated_question)'
    )
    
    args = parser.parse_args()
    
    split_by_category(args.input_file, args.output_dir, args.field_name)


if __name__ == '__main__':
    main()

