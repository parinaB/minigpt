"""
dataset.py

Data pipeline for MiniGPT Phase 1B.
Provides dataset management, tokenization caching, and a random batch generator:
  get_batch(split: str) -> (x, y)

Key design features:
- Strictly maintains train and validation separation (zero leakage).
- Preserves story boundaries: sequences are sampled strictly from within a single story.
  No cross-story concatenation.
- Accounts for <BOS> and <EOS> tokens added during tokenization without duplicate insertion.
- Skips stories shorter than (block_size + 1).
- Creates next-token prediction pairs: x = window[:-1], y = window[1:].
- Returns torch.LongTensor with shapes (batch_size, block_size).
"""

import os
import sys
import random
from typing import Tuple, List, Optional
import torch

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import default_config, MiniGPTConfig
from data.load_dataset import get_tinystories
from tokenizer.word_tokenizer import WordTokenizer


# Path for cached vocabulary
VOCAB_PATH = os.path.join(project_root, "tokenizer", "vocab.json")


def get_or_build_tokenizer(
    vocab_path: str = VOCAB_PATH,
    num_train_stories_for_vocab: int = 10000,
    min_freq: int = 2,
    max_vocab_size: int = 8016,
) -> WordTokenizer:
    """
    Loads an existing fitted WordTokenizer from JSON if available,
    otherwise builds it from the training split and saves it.
    """
    if os.path.exists(vocab_path):
        print(f"Loading cached tokenizer vocabulary from {vocab_path}...")
        return WordTokenizer.load(vocab_path)

    print(f"No cached tokenizer found at {vocab_path}. Building vocabulary on training stories...")
    ds = get_tinystories(split="train")
    train_texts = [ds[i]["text"] for i in range(min(num_train_stories_for_vocab, len(ds)))]
    
    tokenizer = WordTokenizer(lowercase=False)
    tokenizer.build_vocab(train_texts, min_freq=min_freq, max_vocab_size=max_vocab_size)
    
    # Save for fast re-use
    tokenizer.save(vocab_path)
    return tokenizer


class StoryDataset:
    """
    Prepares and caches tokenized stories for a specific split ('train' or 'val').
    Filters out stories shorter than block_size + 1.
    """

    def __init__(
        self,
        split: str = "train",
        tokenizer: Optional[WordTokenizer] = None,
        block_size: int = 128,
        num_stories: Optional[int] = None,
    ):
        """
        Args:
            split: 'train' or 'val' (or 'validation').
            tokenizer: Fitted WordTokenizer. If None, loaded via get_or_build_tokenizer().
            block_size: Sequence context window length.
            num_stories: Optional limit on number of stories to load for fast iteration.
        """
        self.split_name = "train" if split in ["train", "training"] else "validation"
        self.block_size = block_size
        self.min_story_tokens = block_size + 1  # Need at least block_size + 1 tokens for x and y

        self.tokenizer = tokenizer or get_or_build_tokenizer()

        # Load raw stories
        hf_split = "train" if self.split_name == "train" else "validation"
        print(f"Loading raw stories for '{self.split_name}' split...")
        raw_ds = get_tinystories(split=hf_split)

        total_to_load = len(raw_ds) if num_stories is None else min(num_stories, len(raw_ds))
        print(f"Tokenizing {total_to_load:,} stories for '{self.split_name}' (filtering length >= {self.min_story_tokens})...")

        self.tokenized_stories: List[List[int]] = []
        num_skipped = 0

        for i in range(total_to_load):
            story_text = raw_ds[i]["text"].strip()
            # Tokenize with BOS and EOS tokens marking story boundaries
            token_ids = self.tokenizer.encode(story_text, add_bos=True, add_eos=True)

            if len(token_ids) >= self.min_story_tokens:
                self.tokenized_stories.append(token_ids)
            else:
                num_skipped += 1

        print(
            f"'{self.split_name}' split ready: {len(self.tokenized_stories):,} valid stories "
            f"retained ({num_skipped:,} skipped due to length < {self.min_story_tokens})."
        )

    def __len__(self) -> int:
        return len(self.tokenized_stories)

    def sample_window(self) -> Tuple[List[int], List[int]]:
        """
        Randomly samples one (x, y) window from within a single story.
        Guarantees that no sequence crosses between two different stories.

        Returns:
            x (List[int]): Input token sequence of length block_size.
            y (List[int]): Target token sequence of length block_size (shifted by 1).
        """
        if not self.tokenized_stories:
            raise RuntimeError(f"No valid stories found in {self.split_name} split with length >= {self.min_story_tokens}!")

        # Pick a random story
        story = random.choice(self.tokenized_stories)
        
        # Valid start indices such that start_idx + block_size + 1 <= len(story)
        max_start = len(story) - self.min_story_tokens
        start_idx = random.randint(0, max_start)
        
        window = story[start_idx : start_idx + self.min_story_tokens]
        x = window[:-1]
        y = window[1:]
        return x, y


# Default number of stories loaded into pool for responsive batch generation
DEFAULT_TRAIN_STORIES = 10000
DEFAULT_VAL_STORIES = 2000

_PIPELINE_CACHE = {}


def get_dataset(
    split: str,
    tokenizer: Optional[WordTokenizer] = None,
    block_size: int = 128,
    num_stories: Optional[int] = None,
) -> StoryDataset:
    """Retrieves or creates a cached StoryDataset for the given split."""
    if split not in ["train", "val", "validation", "training"]:
        raise ValueError(f"Invalid split '{split}'. Expected 'train' or 'val'.")

    normalized_split = "train" if split in ["train", "training"] else "validation"
    
    # Default to pool sizes if not explicitly overridden
    if num_stories is None:
        num_stories = DEFAULT_TRAIN_STORIES if normalized_split == "train" else DEFAULT_VAL_STORIES

    cache_key = (normalized_split, block_size, num_stories)
    if cache_key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[cache_key] = StoryDataset(
            split=normalized_split,
            tokenizer=tokenizer,
            block_size=block_size,
            num_stories=num_stories,
        )
    return _PIPELINE_CACHE[cache_key]


def get_batch(
    split: str = "train",
    batch_size: Optional[int] = None,
    block_size: Optional[int] = None,
    config: Optional[MiniGPTConfig] = None,
    num_stories: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a randomly sampled batch of input-target pairs (x, y) for training or validation.

    Args:
        split: "train" or "val".
        batch_size: Number of sequences per batch. Defaults to config.batch_size (32).
        block_size: Context length per sequence. Defaults to config.block_size (128).
        config: Optional MiniGPTConfig instance.
        num_stories: Optional cap on stories loaded into the dataset pool.

    Returns:
        x (torch.LongTensor): Shape (batch_size, block_size), dtype torch.long
        y (torch.LongTensor): Shape (batch_size, block_size), dtype torch.long (shifted by 1).
    """
    cfg = config or default_config
    bsz = batch_size or cfg.batch_size
    b_len = block_size or cfg.block_size

    dataset = get_dataset(split=split, block_size=b_len, num_stories=num_stories)

    batch_x = []
    batch_y = []

    for _ in range(bsz):
        x, y = dataset.sample_window()
        batch_x.append(x)
        batch_y.append(y)

    x_tensor = torch.tensor(batch_x, dtype=torch.long)
    y_tensor = torch.tensor(batch_y, dtype=torch.long)
    return x_tensor, y_tensor


if __name__ == "__main__":
    print("Testing get_batch on a 1,000-story slice...")
    x, y = get_batch(split="train", batch_size=4, block_size=16, num_stories=1000)
    print(f"Batch x shape: {x.shape}, dtype: {x.dtype}")
    print(f"Batch y shape: {y.shape}, dtype: {y.dtype}")
    print("\nSample 0 x:", x[0].tolist())
    print("Sample 0 y:", y[0].tolist())
    # Verify exact 1-position shift
    assert (x[0, 1:] == y[0, :-1]).all(), "Target sequence y must be shifted by 1 position relative to x!"
    print("\nAssertion passed: y is strictly shifted by 1 relative to x.")
