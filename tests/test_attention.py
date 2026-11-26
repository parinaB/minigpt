"""
test_attention.py

Comprehensive unit tests for MultiHeadCausalSelfAttention (model/attention.py).

Verifies:
1. Output shape is (B, T, 256).
2. Output dtype is torch.float32.
3. Variable sequence lengths work (T = 1, 16, 64, 128).
4. Sequence length exceeding block_size is rejected with AssertionError.
5. Causal masking verification:
   a. Inspection of attention weight matrix (upper triangle strictly zero).
   b. Output invariance test: altering future tokens has zero effect on past outputs.
6. Training vs. evaluation mode behavior (eval mode is strictly deterministic).
7. Gradient flow: backpropagation produces non-zero gradients on all projections.
8. Configured 4 attention heads with head_dim = 64.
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
from model.attention import MultiHeadCausalSelfAttention


class TestMultiHeadCausalSelfAttention(unittest.TestCase):

    def setUp(self):
        self.config = MiniGPTConfig(
            batch_size=32,
            block_size=128,
            vocab_size=8016,
            embedding_dim=256,
            num_heads=4,
            dropout=0.1,
        )
        self.attn = MultiHeadCausalSelfAttention(
            embedding_dim=self.config.embedding_dim,
            num_heads=self.config.num_heads,
            block_size=self.config.block_size,
            dropout=self.config.dropout,
        )

    def test_output_shape(self):
        """Verify output tensor has shape (B, T, C) = (32, 128, 256)."""
        B = self.config.batch_size
        T = self.config.block_size
        C = self.config.embedding_dim

        x = torch.randn(B, T, C)
        out = self.attn(x)
        self.assertEqual(out.shape, (B, T, C), f"Expected shape {(B, T, C)}, got {out.shape}")

    def test_output_dtype(self):
        """Verify output tensor has dtype torch.float32."""
        x = torch.randn(2, 16, self.config.embedding_dim, dtype=torch.float32)
        out = self.attn(x)
        self.assertEqual(out.dtype, torch.float32)

    def test_variable_sequence_lengths(self):
        """Verify attention works for variable sequence lengths T = 1, 16, 64, 128."""
        test_lengths = [1, 16, 64, 128]
        B = 2
        C = self.config.embedding_dim

        for T in test_lengths:
            x = torch.randn(B, T, C)
            out = self.attn(x)
            self.assertEqual(
                out.shape,
                (B, T, C),
                f"Failed for sequence length T={T}: expected {(B, T, C)}, got {out.shape}"
            )

    def test_exceeding_block_size_raises_error(self):
        """Verify sequences longer than block_size are rejected with AssertionError."""
        oversized_T = self.config.block_size + 1
        x = torch.randn(2, oversized_T, self.config.embedding_dim)
        with self.assertRaises(AssertionError):
            self.attn(x)

    def test_causal_masking_weights_are_strictly_zero(self):
        """Verify all upper-triangular positions in attention weight matrix are strictly 0.0."""
        self.attn.eval()
        T = 16
        x = torch.randn(2, T, self.config.embedding_dim)
        _, weights = self.attn(x, return_attention_weights=True)

        # weights shape: (B, num_heads, T, T)
        # Check that for any row i and column j > i, weight is 0.0
        upper_triangle = torch.triu(weights, diagonal=1)
        max_upper_val = upper_triangle.abs().max().item()
        self.assertEqual(
            max_upper_val,
            0.0,
            f"Causal violation: upper triangle contains non-zero weight {max_upper_val}"
        )

        # Check that rows sum to 1.0 (valid probability distribution)
        row_sums = weights.sum(dim=-1)
        expected_sums = torch.ones_like(row_sums)
        self.assertTrue(
            torch.allclose(row_sums, expected_sums, atol=1e-6),
            "Attention weights along rows do not sum to 1.0!"
        )

    def test_causal_masking_output_invariance(self):
        """
        Verify future tokens have zero influence on earlier token outputs.
        If sequence A and sequence B share the first k tokens, their attention outputs
        for positions 0..k-1 must be numerically identical.
        """
        self.attn.eval()
        T = 20
        k = 10  # Prefix length
        C = self.config.embedding_dim

        # Common prefix of length k
        prefix = torch.randn(1, k, C)

        # Sequence 1: prefix + random continuation 1
        x1 = torch.cat([prefix, torch.randn(1, T - k, C)], dim=1)
        # Sequence 2: prefix + completely different random continuation 2
        x2 = torch.cat([prefix, torch.randn(1, T - k, C)], dim=1)

        with torch.no_grad():
            out1 = self.attn(x1)
            out2 = self.attn(x2)

        # Outputs for the prefix tokens (positions 0..k-1) must match exactly
        prefix_out1 = out1[:, :k, :]
        prefix_out2 = out2[:, :k, :]

        self.assertTrue(
            torch.allclose(prefix_out1, prefix_out2, atol=1e-6),
            "Causal leakage detected: modifying future tokens altered earlier token representations!"
        )

    def test_training_and_eval_modes(self):
        """Verify eval mode disables dropout and produces deterministic outputs."""
        self.attn.eval()
        x = torch.randn(2, 16, self.config.embedding_dim)
        with torch.no_grad():
            out1 = self.attn(x)
            out2 = self.attn(x)
        self.assertTrue(
            torch.equal(out1, out2),
            "In eval mode, attention outputs must be strictly deterministic!"
        )

        # Verify training mode can run
        self.attn.train()
        out_train = self.attn(x)
        self.assertEqual(out_train.shape, (2, 16, self.config.embedding_dim))

    def test_gradient_flow(self):
        """Verify backpropagation produces valid non-zero gradients on all projections."""
        self.attn.train()
        x = torch.randn(2, 8, self.config.embedding_dim, requires_grad=True)
        out = self.attn(x)
        loss = out.sum()
        loss.backward()

        self.assertIsNotNone(x.grad, "Input gradient is None!")
        self.assertFalse(torch.all(x.grad == 0), "Input gradient is all zeros!")

        for name, param in self.attn.named_parameters():
            self.assertIsNotNone(param.grad, f"Gradient for {name} is None!")
            self.assertFalse(
                torch.all(param.grad == 0),
                f"Gradient for {name} is entirely zeros!"
            )

    def test_four_heads_configuration(self):
        """Verify head dimensions and multi-head split properties."""
        self.assertEqual(self.attn.num_heads, 4)
        self.assertEqual(self.attn.head_dim, 64)
        self.assertEqual(self.attn.embedding_dim, 256)


if __name__ == "__main__":
    unittest.main()
