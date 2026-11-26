"""
demo_phase1a.py

End-to-End demonstration for MiniGPT Phase 1A:
1. Loads a representative subset of training stories from TinyStories.
2. Builds the WordTokenizer strictly on training stories.
3. Displays complete token and vocabulary statistics (total tokens, unique tokens, vocab size, top frequent tokens).
4. Demonstrates encoding and decoding on an unseen training story.
5. Demonstrates handling of out-of-vocabulary words (OOV) and validation stories (showing zero train/val leakage).
6. Demonstrates batch sequence padding with <PAD> tokens.
"""

import os
import sys

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets import load_dataset
from tokenizer.word_tokenizer import WordTokenizer


def run_demo():
    print("=" * 80)
    print("MINIGPT PHASE 1A: DATASET PREPARATION & WORD-LEVEL TOKENIZATION DEMO")
    print("=" * 80)

    # 1. Load TinyStories dataset
    print("\n[Step 1] Loading TinyStories dataset from Hugging Face cache...")
    ds = load_dataset("roneneldan/TinyStories")
    print(f"Dataset successfully loaded!")
    print(f"  - Train split size:      {len(ds['train']):,} stories")
    print(f"  - Validation split size: {len(ds['validation']):,} stories")

    # 2. Extract training stories for vocabulary building
    # We use 10,000 training stories (~1.8 million words), which provides rich vocabulary coverage
    # while running quickly and deterministically.
    num_train_stories = 10000
    print(f"\n[Step 2] Building vocabulary over {num_train_stories:,} training stories...")
    train_texts = [ds["train"][i]["text"] for i in range(num_train_stories)]

    tokenizer = WordTokenizer(lowercase=False)
    # min_freq=2 prunes single-occurrence typos/noise while retaining virtually all valid words
    tokenizer.build_vocab(train_texts, min_freq=2)

    # 3. Display vocabulary and token frequency statistics
    print("\n[Step 3] Vocabulary and Token Frequency Statistics:")
    tokenizer.print_vocab_stats(top_n=25)

    # 4. Encoding & Decoding on a Training Story
    print("\n" + "=" * 80)
    print("[Step 4] ENCODING & DECODING ON A SAMPLE STORY (from 'train' split)")
    print("=" * 80)
    
    sample_train_story = ds["train"][0]["text"].strip()
    print("Original Story:")
    print("-" * 60)
    print(sample_train_story)
    print("-" * 60)

    # Encode with BOS and EOS tokens
    encoded_ids = tokenizer.encode(sample_train_story, add_bos=True, add_eos=True)
    print(f"\nTotal encoded token IDs: {len(encoded_ids)}")
    print(f"First 25 Token IDs: {encoded_ids[:25]} ...")
    print(f"Last 5 Token IDs:   {encoded_ids[-5:]}")

    # Decode back to text
    decoded_story = tokenizer.decode(encoded_ids, skip_special_tokens=True)
    print("\nReconstructed (Decoded) Story:")
    print("-" * 60)
    print(decoded_story)
    print("-" * 60)

    # 5. Validation Story & Leakage Prevention Test
    print("\n" + "=" * 80)
    print("[Step 5] VALIDATION STORY & OUT-OF-VOCABULARY (OOV) HANDLING")
    print("=" * 80)
    print("Testing on a story from the 'validation' split (never seen during vocab building)...")
    
    val_story = ds["validation"][1]["text"].strip()  # Story about Roxy the rhinoceros
    print("\nValidation Story Snippet:")
    print("-" * 60)
    print(val_story[:350] + " ...")
    print("-" * 60)

    val_encoded = tokenizer.encode(val_story, add_bos=True, add_eos=True)
    
    # Inspect out-of-vocabulary tokens mapped to <UNK> (ID 1)
    tokens_raw = tokenizer.decode(val_encoded, skip_special_tokens=False).split()
    oov_tokens = [
        ds["validation"][1]["text"].split()[i] 
        for i, tid in enumerate(val_encoded[1:-1]) 
        if tid == tokenizer.unk_token_id and i < len(ds["validation"][1]["text"].split())
    ]
    unk_count = val_encoded.count(tokenizer.unk_token_id)
    unk_rate = (unk_count / len(val_encoded)) * 100

    print(f"\nValidation Encoding Stats:")
    print(f"  - Total token IDs:       {len(val_encoded)}")
    print(f"  - <UNK> tokens (ID 1):   {unk_count} ({unk_rate:.2f}%)")
    print(f"  - Vocabulary Leakage:    NONE (Vocabulary was fitted strictly on 'train')")

    print("\nDecoded Validation Story (with <UNK> markers visible):")
    print("-" * 60)
    decoded_with_unk = tokenizer.decode(val_encoded, skip_special_tokens=False)
    print(decoded_with_unk[:400] + " ...")
    print("-" * 60)

    # 6. Batch Padding Demonstration (<PAD> ID 0)
    print("\n" + "=" * 80)
    print("[Step 6] BATCH SEQUENCE PADDING DEMONSTRATION (<PAD> ID 0)")
    print("=" * 80)
    
    seq_a = tokenizer.encode("Lily loved her small puppy.", add_eos=True)
    seq_b = tokenizer.encode("Once upon a time, there was a fast little blue car named Beep who loved sunshine.", add_eos=True)
    
    max_len = max(len(seq_a), len(seq_b))
    padded_a = seq_a + [tokenizer.pad_token_id] * (max_len - len(seq_a))
    padded_b = seq_b + [tokenizer.pad_token_id] * (max_len - len(seq_b))

    print(f"Sequence A (length {len(seq_a)}):  {seq_a}")
    print(f"Sequence B (length {len(seq_b)}): {seq_b}")
    print(f"\nAligned Batch (padded to length {max_len}):")
    print(f"Padded A: {padded_a}")
    print(f"Padded B: {padded_b}")
    print("=" * 80)
    print("Phase 1A milestone requirements successfully demonstrated!")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
