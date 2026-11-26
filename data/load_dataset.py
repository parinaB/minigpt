"""
load_dataset.py

Provides modular helper functions to load the TinyStories dataset from Hugging Face.
Dataset: roneneldan/TinyStories (https://huggingface.co/datasets/roneneldan/TinyStories)

Why this is needed:
- Encapsulates the dataset retrieval logic in one place.
- Supports both cached disk loading and streaming mode.
- Avoids repetitive loading code across data inspection, preprocessing, and training.
"""

from datasets import load_dataset, DatasetDict, Dataset, IterableDataset
from typing import Optional, Union


def get_tinystories(
    split: Optional[str] = None,
    streaming: bool = False
) -> Union[DatasetDict, Dataset, IterableDataset]:
    """
    Load the TinyStories dataset from the Hugging Face Hub.

    Args:
        split (str, optional): The specific split to load, e.g., 'train' or 'validation'.
                               If None, returns a DatasetDict containing all splits.
        streaming (bool): If True, streams records on-the-fly without downloading
                          the entire dataset upfront. Useful for quick inspection.

    Returns:
        DatasetDict, Dataset, or IterableDataset: The loaded Hugging Face dataset.
    
    Explanation of operations:
    1. `load_dataset("roneneldan/TinyStories")`:
       Queries the Hugging Face Hub, downloads the parquet/arrow data files, and caches
       them locally under ~/.cache/huggingface/datasets.
    2. PyArrow memory-mapping:
       Hugging Face datasets are backed by Apache Arrow tables on disk. When loaded in
       non-streaming mode, records are memory-mapped rather than loaded entirely into RAM.
       This ensures minimal memory overhead even with hundreds of thousands of stories.
    """
    print(f"Loading TinyStories dataset (split={split!r}, streaming={streaming})...")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=streaming)
    return ds


if __name__ == "__main__":
    # Quick self-test in streaming mode to ensure connectivity
    ds_stream = get_tinystories(split="train", streaming=True)
    first_example = next(iter(ds_stream))
    print("\nSelf-test successful! First story snippet:")
    print(first_example["text"][:150] + "...")
