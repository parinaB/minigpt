"""
feedforward.py

Position-wise Feed-Forward Network (FFN / MLP) for MiniGPT.

Why this is needed:
1. Computation vs. Communication:
   - Self-Attention is a communication mechanism: it allows tokens to exchange information
     across time steps through weighted averages.
   - The Feed-Forward Network is a computation mechanism: it operates on each token independently
     at each position, applying non-linear transformations to process and integrate the
     information gathered by attention.
2. Feature Expansion (4x):
   - By expanding from embedding_dim (256) to 4 * embedding_dim (1024) and back, the network
     creates an expressive latent space for complex non-linear feature interactions.
   - Researchers frequently describe the FFN layers as key-value associative memories where
     factual knowledge and linguistic patterns are stored within the Transformer.
3. GELU Activation:
   - Gaussian Error Linear Unit (GELU) weights inputs by their probability under a Gaussian
     distribution, avoiding the hard zero-gradient cutoff of standard ReLU and allowing smoother
     optimization in modern GPT architectures.
"""

import torch
import torch.nn as nn
from typing import Optional


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network:
        Linear(embedding_dim -> 4 * embedding_dim)
        GELU()
        Linear(4 * embedding_dim -> embedding_dim)
        Dropout(dropout)

    Input:
        x (torch.Tensor): FloatTensor of shape (B, T, C),
                          where B = batch_size, T = sequence_length, C = embedding_dim (256).
    Output:
        out (torch.Tensor): FloatTensor of shape (B, T, C).
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
    ):
        """
        Args:
            embedding_dim (int): Dimensionality of input and output token representations.
            d_ff (int, optional): Hidden expansion dimension. Defaults to 4 * embedding_dim (1024).
            dropout (float): Dropout probability applied after the second linear projection.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.d_ff = d_ff if d_ff is not None else 4 * embedding_dim
        self.dropout_rate = dropout

        # 1. First linear projection: expands representation dimension 4x (256 -> 1024)
        self.fc1 = nn.Linear(self.embedding_dim, self.d_ff)

        # 2. Non-linear activation: Gaussian Error Linear Unit (GELU)
        self.act = nn.GELU()

        # 3. Second linear projection: projects back to embedding dimension (1024 -> 256)
        self.fc2 = nn.Linear(self.d_ff, self.embedding_dim)

        # 4. Dropout regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the feed-forward transformation independently across every token.

        Args:
            x (torch.Tensor): Tensor of shape (B, T, C).

        Returns:
            torch.Tensor: Transformed tensor of shape (B, T, C).
        """
        assert x.shape[-1] == self.embedding_dim, (
            f"Expected input feature dimension {self.embedding_dim}, got {x.shape[-1]}"
        )

        # (B, T, 256) -> (B, T, 1024)
        h = self.fc1(x)

        # Non-linear activation
        h = self.act(h)

        # (B, T, 1024) -> (B, T, 256)
        h = self.fc2(h)

        # Regularization
        out = self.dropout(h)

        return out


if __name__ == "__main__":
    # Self-test demonstration
    B, T, C = 2, 8, 256
    ffn = FeedForward(embedding_dim=C, dropout=0.1)

    dummy_x = torch.randn(B, T, C)
    out = ffn(dummy_x)

    print("FeedForward self-test:")
    print(f"  Input shape:        {dummy_x.shape} (B={B}, T={T}, C={C})")
    print(f"  Intermediate dim:   {ffn.d_ff} (4 * {C})")
    print(f"  Output shape:       {out.shape} (B={B}, T={T}, C={C})")
    assert out.shape == dummy_x.shape
    print("  Self-test passed successfully!")
