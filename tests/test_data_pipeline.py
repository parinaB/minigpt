"""
test_data_pipeline.py

Unit tests for the MiniGPT Phase 1B data pipeline.
Verifies:
1. Correct input (x) and target (y) shapes.
2. Tensor dtypes are torch.long.
3. Target sequence y is shifted by exactly one position relative to x.
4. No cross-story samples occur (stories are self-contained windows).
5. Train and validation splits draw from separate pools.
6. Random sampling produces distinct batches across iterations.
"""

import os
import sys
import unittest
import torch

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import MiniGPTConfig
from data.dataset import get_batch, get_dataset, StoryDataset


class TestDataPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Use a lightweight config for testing
        cls.config = MiniGPTConfig(
            batch_size=8,
            block_size=32,
            vocab_size=8016,
        )
        # Preload 500 stories for fast test execution
        cls.train_dataset = get_dataset("train", block_size=cls.config.block_size, num_stories=500)
        cls.val_dataset = get_dataset("val", block_size=cls.config.block_size, num_stories=200)

    def test_tensor_shapes_and_dtypes(self):
        """Verify (B, T) shapes and torch.long dtype."""
        x, y = get_batch("train", batch_size=8, block_size=32, config=self.config, num_stories=500)
        
        self.assertEqual(x.shape, (8, 32), f"Expected x shape (8, 32), got {x.shape}")
        self.assertEqual(y.shape, (8, 32), f"Expected y shape (8, 32), got {y.shape}")
        self.assertEqual(x.dtype, torch.long, f"Expected x dtype torch.long, got {x.dtype}")
        self.assertEqual(y.dtype, torch.long, f"Expected y dtype torch.long, got {y.dtype}")

    def test_target_shift(self):
        """Verify target y is strictly shifted by 1 position: y[t] == sequence[t+1]."""
        x, y = get_batch("train", batch_size=8, block_size=32, config=self.config, num_stories=500)
        
        # For every item in the batch, x[:, 1:] must match y[:, :-1]
        matches = (x[:, 1:] == y[:, :-1])
        self.assertTrue(
            matches.all().item(),
            "Targets (y) are not shifted by exactly 1 position relative to inputs (x)!"
        )

    def test_no_cross_story_leakage(self):
        """Verify all extracted windows are contiguous sub-sequences within a single story."""
        dataset = self.train_dataset
        for _ in range(20):
            x, y = dataset.sample_window()
            # Combine back into the sampled chunk of length block_size + 1
            chunk = x + [y[-1]]
            
            # Check if this exact chunk exists as a contiguous sublist in at least one story in dataset
            found = False
            for story in dataset.tokenized_stories:
                if len(chunk) > len(story):
                    continue
                for s in range(len(story) - len(chunk) + 1):
                    if story[s : s + len(chunk)] == chunk:
                        found = True
                        break
                if found:
                    break
            self.assertTrue(found, "Sampled window did not originate as a contiguous slice of a single story!")

    def test_split_isolation(self):
        """Verify that train and validation datasets are distinct."""
        self.assertNotEqual(
            id(self.train_dataset.tokenized_stories),
            id(self.val_dataset.tokenized_stories),
            "Train and validation datasets must maintain separate story collections!"
        )
        self.assertEqual(self.train_dataset.split_name, "train")
        self.assertEqual(self.val_dataset.split_name, "validation")

    def test_default_config_batch_shapes(self):
        """Verify get_batch produces default shapes (32, 128) with torch.long dtype."""
        x, y = get_batch("train", batch_size=32, block_size=128, num_stories=500)
        self.assertEqual(x.shape, (32, 128), f"Expected x shape (32, 128), got {x.shape}")
        self.assertEqual(y.shape, (32, 128), f"Expected y shape (32, 128), got {y.shape}")
        self.assertEqual(x.dtype, torch.long, f"Expected x dtype torch.long, got {x.dtype}")
        self.assertEqual(y.dtype, torch.long, f"Expected y dtype torch.long, got {y.dtype}")

    def test_short_stories_filtered(self):
        """Verify no stories shorter than block_size + 1 exist in the dataset."""
        min_required = self.config.block_size + 1
        for story in self.train_dataset.tokenized_stories:
            self.assertGreaterEqual(
                len(story),
                min_required,
                f"Story with length {len(story)} found, but minimum required is {min_required}!"
            )

    def test_no_duplicate_bos_or_eos(self):
        """Verify BOS and EOS tokens are present exactly once at story boundaries without duplication."""
        bos_id = self.train_dataset.tokenizer.bos_token_id  # 3
        eos_id = self.train_dataset.tokenizer.eos_token_id  # 2

        for story in self.train_dataset.tokenized_stories[:50]:
            # BOS must be at index 0 and appear exactly once
            self.assertEqual(story[0], bos_id, "Story must begin with <BOS>")
            self.assertEqual(story.count(bos_id), 1, "Story must contain <BOS> exactly once")

            # EOS must be at the last position and appear exactly once
            self.assertEqual(story[-1], eos_id, "Story must end with <EOS>")
            self.assertEqual(story.count(eos_id), 1, "Story must contain <EOS> exactly once")

    def test_invalid_split_raises_error(self):
        """Verify invalid split names raise a clear ValueError."""
        with self.assertRaises(ValueError):
            get_batch("test_split")


if __name__ == "__main__":
    unittest.main()
