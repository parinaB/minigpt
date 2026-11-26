"""
test_feedforward.py

Comprehensive unit tests for FeedForward module (model/feedforward.py).

Verifies:
1. Output shape is unchanged (B, T, C) -> (B, T, C).
2. Output dtype is torch.float32.
3. Works with various sequence lengths (T = 1, 16, 64, 128).
4. Intermediate dimension correctly expands to 4 * embedding_dim (1024).
5. Gradients flow through both linear layers during backpropagation.
6. Dropout behaves differently in training and evaluation modes.
7. Invalid input feature dimensions trigger an AssertionError.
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
from model.feedforward import FeedForward


class TestFeedForward(unittest.TestCase):

    def setUp(self):
        self.config = MiniGPTConfig(
            batch_size=32,
            block_size=128,
            vocab_size=8016,
            embedding_dim=256,
            dropout=0.1,
        )
        self.ffn = FeedForward(
            embedding_dim=self.config.embedding_dim,
            dropout=self.config.dropout,
        )

    def test_output_shape(self):
        """Verify output tensor preserves (B, T, C) shape."""
        B = self.config.batch_size
        T = self.config.block_size
        C = self.config.embedding_dim

        x = torch.randn(B, T, C)
        out = self.ffn(x)
        self.assertEqual(out.shape, (B, T, C), f"Expected shape {(B, T, C)}, got {out.shape}")

    def test_output_dtype(self):
        """Verify output tensor has dtype torch.float32."""
        x = torch.randn(2, 16, self.config.embedding_dim, dtype=torch.float32)
        out = self.ffn(x)
        self.assertEqual(out.dtype, torch.float32)

    def test_variable_sequence_lengths(self):
        """Verify FFN works with different sequence lengths up to block_size."""
        lengths = [1, 16, 64, 128]
        B = 2
        C = self.config.embedding_dim

        for T in lengths:
            x = torch.randn(B, T, C)
            out = self.ffn(x)
            self.assertEqual(
                out.shape,
                (B, T, C),
                f"Failed for sequence length T={T}: expected {(B, T, C)}, got {out.shape}"
            )

    def test_intermediate_dimension_expansion(self):
        """Verify intermediate hidden dimension expands to 4 * embedding_dim (1024)."""
        expected_d_ff = 4 * self.config.embedding_dim  # 4 * 256 = 1024
        self.assertEqual(self.ffn.d_ff, expected_d_ff)
        self.assertEqual(self.ffn.fc1.out_features, expected_d_ff)
        self.assertEqual(self.ffn.fc2.in_features, expected_d_ff)
        self.assertEqual(self.ffn.fc2.out_features, self.config.embedding_dim)

    def test_gradient_flow(self):
        """Verify gradients flow backward through both linear projections."""
        self.ffn.train()
        x = torch.randn(2, 8, self.config.embedding_dim, requires_grad=True)
        out = self.ffn(x)
        loss = out.sum()
        loss.backward()

        # Check gradient on input
        self.assertIsNotNone(x.grad, "Input gradient is None!")
        self.assertFalse(torch.all(x.grad == 0), "Input gradient is all zeros!")

        # Check gradients on fc1 and fc2 weights and biases
        self.assertIsNotNone(self.ffn.fc1.weight.grad, "fc1 weight gradient is None!")
        self.assertFalse(torch.all(self.ffn.fc1.weight.grad == 0), "fc1 weight gradient is all zeros!")
        self.assertIsNotNone(self.ffn.fc2.weight.grad, "fc2 weight gradient is None!")
        self.assertFalse(torch.all(self.ffn.fc2.weight.grad == 0), "fc2 weight gradient is all zeros!")

    def test_dropout_train_vs_eval(self):
        """Verify dropout is active in train() and inactive in eval()."""
        x = torch.randn(2, 16, self.config.embedding_dim)

        # In eval mode, outputs must be strictly deterministic
        self.ffn.eval()
        with torch.no_grad():
            eval_out1 = self.ffn(x)
            eval_out2 = self.ffn(x)
        self.assertTrue(
            torch.equal(eval_out1, eval_out2),
            "In eval mode, repeated forward passes must produce identical outputs!"
        )

        # In train mode with dropout > 0, outputs should show stochastic differences across runs
        self.ffn.train()
        # Use high dropout to guarantee statistical divergence
        high_dropout_ffn = FeedForward(embedding_dim=self.config.embedding_dim, dropout=0.5)
        high_dropout_ffn.train()
        train_out1 = high_dropout_ffn(x)
        train_out2 = high_dropout_ffn(x)
        self.assertFalse(
            torch.equal(train_out1, train_out2),
            "In train mode with dropout=0.5, subsequent runs should differ due to stochastic masking!"
        )

    def test_invalid_input_dimension_handled(self):
        """Verify invalid input channel dimension triggers an assertion error."""
        wrong_C = self.config.embedding_dim + 10  # 266 instead of 256
        x = torch.randn(2, 16, wrong_C)
        with self.assertRaises(AssertionError):
            self.ffn(x)


if __name__ == "__main__":
    unittest.main()
