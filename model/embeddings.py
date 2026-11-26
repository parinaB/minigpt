"""
embeddings.py

Token and learned positional embeddings for MiniGPT.

Why this is needed:
1. Token Embedding: Discrete integer token IDs cannot be directly processed by neural
   network matrix multiplications. Token embeddings map each ID to a continuous 256-dimensional
   vector representation where semantic relationships can be learned.
2. Positional Embedding: The Transformer's self-attention operation is order-independent
   (permutation-equivariant). Without positional information, the model treats "The dog bit the cat"
   and "The cat bit the dog" identically. Learned positional embeddings inject token order awareness.
"""

import torch
import torch.nn as nn


class GPTEmbeddings(nn.Module):
    """
    Combines learned Token Embeddings and learned Positional Embeddings with Dropout.

    Input:
        x (torch.Tensor): LongTensor of token IDs of shape (B, T),
                          where B is batch_size, and T is sequence length (T <= block_size).
    Output:
        embeddings (torch.Tensor): FloatTensor of shape (B, T, C),
                                   where C is embedding_dim (256).
    """

    def __init__(
        self,
        vocab_size: int = 8016,
        embedding_dim: int = 256,
        block_size: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.block_size = block_size

        # 1. Token embedding table: shape (vocab_size, embedding_dim) -> (8016, 256)
        # Maps each integer token ID (0 to 8015) to a continuous vector of dimension C
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)

        # 2. Learned positional embedding table: shape (block_size, embedding_dim) -> (128, 256)
        # Maps each time-step position index (0 to 127) to a continuous vector of dimension C
        self.position_embedding = nn.Embedding(block_size, embedding_dim)

        # 3. Dropout layer to regularize the combined representation
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of token IDs with shape (batch_size, sequence_length) -> (B, T).

        Returns:
            Tensor of combined embeddings with shape (batch_size, sequence_length, embedding_dim) -> (B, T, C).
        """
        B, T = x.shape
        assert T <= self.block_size, (
            f"Sequence length {T} exceeds maximum configured block_size {self.block_size}"
        )

        # Positions are indices [0, 1, 2, ..., T - 1] placed on the same device as input x
        positions = torch.arange(0, T, dtype=torch.long, device=x.device)  # shape: (T,)

        # Token embeddings: (B, T) -> (B, T, C)
        tok_emb = self.token_embedding(x)

        # Positional embeddings: (T,) -> (T, C)
        pos_emb = self.position_embedding(positions)

        # Element-wise addition: (B, T, C) + (T, C) -> (B, T, C)
        # PyTorch automatically broadcasts (T, C) across the batch dimension B
        x_emb = tok_emb + pos_emb

        # Apply dropout regularization
        return self.dropout(x_emb)


if __name__ == "__main__":
    # Self-test demonstration
    B, T = 4, 16
    vocab_size = 8016
    embedding_dim = 256
    block_size = 128

    layer = GPTEmbeddings(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        block_size=block_size,
        dropout=0.1,
    )

    dummy_ids = torch.randint(0, vocab_size, (B, T), dtype=torch.long)
    out = layer(dummy_ids)

    print("GPTEmbeddings self-test:")
    print(f"  Input shape:  {dummy_ids.shape} (B={B}, T={T})")
    print(f"  Output shape: {out.shape} (B={B}, T={T}, C={embedding_dim})")
    assert out.shape == (B, T, embedding_dim)
    print("  Self-test passed!")
