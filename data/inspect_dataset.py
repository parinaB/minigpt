"""
inspect_dataset.py

Inspects the TinyStories dataset:
1. Available splits ('train', 'validation') and their sizes.
2. Dataset features and column names.
3. Reading and examining full sample stories.
4. Analyzing character distributions, punctuation types, and whitespace patterns.
5. Computing story length metrics (characters and estimated word counts).

Why this is needed:
- Inspecting data before preprocessing prevents making incorrect assumptions about text format.
- Directly examines vocabulary diversity, punctuation consistency, and edge cases.
"""

import sys
import string
import unicodedata
from collections import Counter
from datasets import load_dataset


def inspect_tinystories():
    print("=" * 80)
    print("STEP 1: LOADING DATASET METADATA & STRUCTURE")
    print("=" * 80)

    # load_dataset without split loads all splits into a DatasetDict
    print("Executing: ds = load_dataset('roneneldan/TinyStories')")
    print("Note: Hugging Face uses memory-mapped Arrow tables under the hood,")
    print("so loading the dataset does not load everything into RAM.\n")
    
    ds = load_dataset("roneneldan/TinyStories")

    print(f"Dataset type: {type(ds)}")
    print(f"Available splits: {list(ds.keys())}\n")

    # Inspect splits, counts, and column names
    print("=" * 80)
    print("STEP 2: SPLITS, COLUMNS & EXAMPLE COUNTS")
    print("=" * 80)
    for split_name, split_data in ds.items():
        print(f"Split: '{split_name}'")
        print(f"  - Number of examples: {len(split_data):,}")
        print(f"  - Columns: {split_data.column_names}")
        print(f"  - Features: {split_data.features}")
        print()

    # Extract sample stories
    print("=" * 80)
    print("STEP 3: SAMPLE STORIES INSPECTION")
    print("=" * 80)
    
    num_samples = 3
    for split_name in ["train", "validation"]:
        print(f"\n--- Reading {num_samples} Samples from '{split_name}' split ---")
        for i in range(num_samples):
            story_text = ds[split_name][i]["text"]
            char_count = len(story_text)
            words = story_text.split()
            word_count = len(words)
            print(f"\n[Split: {split_name} | Example #{i+1} | Chars: {char_count} | Approx Words: {word_count}]")
            print("-" * 60)
            # Print story with visual quote formatting
            print(story_text.strip())
            print("-" * 60)

    # Detailed text and character inspection over a representative sample
    print("\n" + "=" * 80)
    print("STEP 4: TEXT FORMAT, PUNCTUATION & SPECIAL CHARACTER ANALYSIS")
    print("=" * 80)
    
    sample_size = 1000
    print(f"Analyzing {sample_size} stories from 'train' split for character & structural properties...\n")
    
    char_counter = Counter()
    punctuation_counter = Counter()
    special_char_counter = Counter()
    whitespace_types = Counter()
    story_lengths_chars = []
    story_lengths_words = []

    for i in range(min(sample_size, len(ds["train"]))):
        text = ds["train"][i]["text"]
        story_lengths_chars.append(len(text))
        words = text.split()
        story_lengths_words.append(len(words))
        
        for ch in text:
            char_counter[ch] += 1
            if ch in string.punctuation:
                punctuation_counter[ch] += 1
            elif ch in string.whitespace:
                if ch == " ":
                    whitespace_types["Space (' ')"] += 1
                elif ch == "\n":
                    whitespace_types["Newline ('\\n')"] += 1
                elif ch == "\t":
                    whitespace_types["Tab ('\\t')"] += 1
                elif ch == "\r":
                    whitespace_types["Carriage Return ('\\r')"] += 1
                else:
                    whitespace_types[f"Other Whitespace (U+{ord(ch):04X})"] += 1
            elif not ch.isalnum():
                name = unicodedata.name(ch, "UNKNOWN")
                special_char_counter[(ch, name)] += 1

    # Length statistics
    avg_chars = sum(story_lengths_chars) / len(story_lengths_chars)
    avg_words = sum(story_lengths_words) / len(story_lengths_words)
    min_words = min(story_lengths_words)
    max_words = max(story_lengths_words)

    print(f"Story Length Metrics (over {sample_size} stories):")
    print(f"  - Average character length: {avg_chars:.1f} characters")
    print(f"  - Average word count:       {avg_words:.1f} words")
    print(f"  - Min word count:           {min_words} words")
    print(f"  - Max word count:           {max_words} words\n")

    print(f"Whitespace Distribution:")
    for ws_name, count in whitespace_types.most_common():
        print(f"  - {ws_name:<25}: {count:,}")
    print()

    print(f"Punctuation Marks Encountered (sorted by frequency):")
    for p, count in punctuation_counter.most_common():
        print(f"  - Symbol '{p}': {count:,} occurrences")
    print()

    print(f"Non-ASCII / Non-Standard Characters:")
    if special_char_counter:
        for (ch, name), count in special_char_counter.most_common(10):
            print(f"  - Character '{ch}' (U+{ord(ch):04X}, {name}): {count:,} occurrences")
    else:
        print("  - None detected! Text consists entirely of standard ASCII characters.")
    print()

    print("=" * 80)
    print("STEP 5: PREPROCESSING DECISIONS SUMMARY BASED ON FINDINGS")
    print("=" * 80)
    print("1. Text Format: Each story is a contiguous string of standard English narrative.")
    print("2. Punctuation: Standard sentence punctuation (. , ! ? \" ' -) is heavily present")
    print("   and serves as crucial syntactic boundary markers. Punctuation MUST be preserved")
    print("   as individual tokens.")
    print("3. Casing: Proper nouns and sentence beginnings use standard uppercase letters.")
    print("   Retaining casing maintains proper grammatical generation.")
    print("4. Special Characters: TinyStories is clean synthetic text without HTML or noisy artifacts.")
    print("=" * 80)


if __name__ == "__main__":
    inspect_tinystories()
