"""
attention.py

Scaled Dot-Product Multi-Head Causal Self-Attention for MiniGPT.

Why this is needed:
1. Self-Attention allows each token in a sequence to dynamically attend to (weigh) information
   from other tokens in its context.
2. Queries, Keys, and Values (Q, K, V) decouple:
   - What a token is searching for (Query),
   - What a token advertises its identity as (Key),
   - What information a token actually transmits (Value).
3. Causal Masking: In autoregressive language modeling (decoder-only GPT), token t must only
   attend to past and present tokens (positions <= t). Future tokens (positions > t) are masked
   out with -inf so their softmax probability becomes strictly 0.0.
4. Multi-Head Attention splits the 256-dimensional embedding space into 4 heads of 64 dimensions each.
   This allows the model to attend to different types of contextual relationships (e.g. grammar,
   pronoun antecedents, narrative themes) in parallel.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union


class MultiHeadCausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention module.

    Input:
        x (torch.Tensor): FloatTensor of shape (B, T, C),
                          where B = batch_size, T = sequence_length, C = embedding_dim (256).
    Output:
        out (torch.Tensor): FloatTensor of shape (B, T, C).
        (optional) attn_weights (torch.Tensor): FloatTensor of shape (B, num_heads, T, T).
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 4,
        block_size: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embedding_dim % num_heads == 0, (
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads  # 256 // 4 = 64
        self.block_size = block_size

        # 1. Three separate learnable linear projections for Query, Key, and Value
        # Each preserves the full embedding_dim (256) before splitting across heads
        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)

        # 2. Final linear output projection combining all attention heads
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        # 3. Regularization: dropout on attention weights and output projection
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # 4. Causal mask buffer: lower-triangular matrix of 1s
        # Registered as buffer so it moves with model to CPU/GPU and is not updated by optimizers
        # Shape: (1, 1, block_size, block_size) for seamless broadcasting across (B, num_heads, T, T)
        causal_mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, block_size, block_size))

    def forward(
        self,
        x: torch.Tensor,
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass for Multi-Head Causal Self-Attention.

        Args:
            x: Input tensor of shape (B, T, C).
            return_attention_weights: If True, also returns the attention weight matrix.

        Returns:
            out: Output tensor of shape (B, T, C).
            attn_weights (optional): Attention weights of shape (B, num_heads, T, T).
        """
        B, T, C = x.shape
        assert T <= self.block_size, (
            f"Sequence length {T} exceeds maximum configured block_size {self.block_size}"
        )
        assert C == self.embedding_dim, (
            f"Input channel dimension {C} does not match embedding_dim {self.embedding_dim}"
        )

        # Step 1: Project input to Query, Key, Value representations
        # Shape: (B, T, C) -> (B, T, 256)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Step 2: Reshape and transpose into multiple attention heads
        # (B, T, C) -> (B, T, num_heads, head_dim) -> (B, num_heads, T, head_dim)
        # Dimensions: (B, 4, T, 64)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Step 3: Compute Scaled Dot-Product Attention scores
        # q @ k.transpose(-2, -1): (B, 4, T, 64) @ (B, 4, 64, T) -> (B, 4, T, T)
        # Scaled by sqrt(head_dim) = sqrt(64) = 8.0 to avoid vanishing gradients
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Step 4: Apply Causal Masking
        # Slice mask up to current active sequence length T
        # Positions where mask == 0 (future tokens) are filled with -inf
        mask = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Step 5: Convert scores to probabilities via Softmax along last dimension
        # Shape: (B, 4, T, T)
        # Future positions with -inf become exp(-inf) / sum = 0.0
        attn_weights = F.softmax(scores, dim=-1)

        # Apply attention dropout
        attn_weights_dropped = self.attn_dropout(attn_weights)

        # Step 6: Multiply attention weights by Value vectors
        # (B, 4, T, T) @ (B, 4, T, 64) -> (B, 4, T, 64)
        head_outputs = torch.matmul(attn_weights_dropped, v)

        # Step 7: Concatenate heads and project output
        # (B, 4, T, 64) -> (B, T, 4, 64) -> (B, T, 256)
        combined = head_outputs.transpose(1, 2).contiguous().view(B, T, C)

        # Final linear projection and residual dropout
        # (B, T, 256) -> (B, T, 256)
        out = self.resid_dropout(self.out_proj(combined))

        if return_attention_weights:
            return out, attn_weights
        return out


# Convenient alias
CausalSelfAttention = MultiHeadCausalSelfAttention


if __name__ == "__main__":
    # Self-test demonstration
    B, T, C = 2, 8, 256
    num_heads = 4
    block_size = 128

    attn = MultiHeadCausalSelfAttention(
        embedding_dim=C,
        num_heads=num_heads,
        block_size=block_size,
        dropout=0.1,
    )

    dummy_x = torch.randn(B, T, C)
    out, weights = attn(dummy_x, return_attention_weights=True)

    print("MultiHeadCausalSelfAttention self-test:")
    print(f"  Input shape:       {dummy_x.shape} (B={B}, T={T}, C={C})")
    print(f"  Output shape:      {out.shape} (B={B}, T={T}, C={C})")
    print(f"  Weights shape:     {weights.shape} (B={B}, heads={num_heads}, T={T}, T={T})")
    print(f"  Causal check:      Upper-triangle weights sum = {torch.triu(weights, diagonal=1).sum().item():.6f}")
    assert torch.allclose(torch.triu(weights, diagonal=1), torch.zeros_like(torch.triu(weights, diagonal=1)))
    print("  Self-test passed successfully!")
