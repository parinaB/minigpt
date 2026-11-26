"""
test_embeddings.py

Unit tests for GPTEmbeddings module (model/embeddings.py).
Tests:
1. Expected tensor output shape (B, T, C).
2. Correct float32 data type.
3. Variable sequence length support (T <= block_size).
4. Boundary assertion error when T > block_size.
5. Deterministic evaluation mode behavior (dropout disabled).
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
from model.embeddings import GPTEmbeddings


class TestGPTEmbeddings(unittest.TestCase):

    def setUp(self):
        self.config = MiniGPTConfig(
            batch_size=32,
            block_size=128,
            vocab_size=8016,
            embedding_dim=256,
            dropout=0.1,
        )
        self.emb = GPTEmbeddings(
            vocab_size=self.config.vocab_size,
            embedding_dim=self.config.embedding_dim,
            block_size=self.config.block_size,
            dropout=self.config.dropout,
        )

    def test_output_shape_and_dtype(self):
        """Verify (B, T) token IDs produce (B, T, C) float32 tensors."""
        B, T = self.config.batch_size, self.config.block_size
        dummy_x = torch.randint(0, self.config.vocab_size, (B, T), dtype=torch.long)
        out = self.emb(dummy_x)

        self.assertEqual(
            out.shape,
            (B, T, self.config.embedding_dim),
            f"Expected shape {(B, T, self.config.embedding_dim)}, got {out.shape}"
        )
        self.assertEqual(out.dtype, torch.float32, f"Expected float32, got {out.dtype}")

    def test_variable_sequence_length(self):
        """Verify embeddings support any sequence length T <= block_size."""
        # Short sequence (T = 5)
        short_x = torch.randint(0, self.config.vocab_size, (4, 5), dtype=torch.long)
        out_short = self.emb(short_x)
        self.assertEqual(out_short.shape, (4, 5, self.config.embedding_dim))

        # Single token (T = 1)
        single_x = torch.randint(0, self.config.vocab_size, (1, 1), dtype=torch.long)
        out_single = self.emb(single_x)
        self.assertEqual(out_single.shape, (1, 1, self.config.embedding_dim))

    def test_exceeding_block_size_raises_error(self):
        """Verify sequence longer than block_size triggers assertion error."""
        oversized_x = torch.randint(0, self.config.vocab_size, (2, self.config.block_size + 1), dtype=torch.long)
        with self.assertRaises(AssertionError):
            self.emb(oversized_x)

    def test_eval_mode_deterministic(self):
        """Verify dropout is disabled during eval mode, ensuring deterministic output."""
        self.emb.eval()
        dummy_x = torch.randint(0, self.config.vocab_size, (2, 10), dtype=torch.long)
        out1 = self.emb(dummy_x)
        out2 = self.emb(dummy_x)
        self.assertTrue(torch.equal(out1, out2), "Embeddings must be strictly deterministic in eval mode!")


if __name__ == "__main__":
    unittest.main()
