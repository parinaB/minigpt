"""
config.py

Central configuration parameters for MiniGPT Phase 1B.
Defines hyperparameters for data batching and the GPT decoder-only Transformer architecture.
"""

from dataclasses import dataclass


@dataclass
class MiniGPTConfig:
    # Data pipeline settings
    batch_size: int = 32       # Number of independent sequences processed in parallel
    block_size: int = 128      # Maximum context window length (number of input tokens)

    # Architecture settings
    vocab_size: int = 8016     # Vocabulary size (matches Phase 1A WordTokenizer)
    embedding_dim: int = 256   # Dimensionality of token and positional embeddings (d_model)
    num_heads: int = 4         # Number of parallel attention heads (embedding_dim must be divisible by num_heads)
    num_layers: int = 4        # Number of Transformer blocks stacked sequentially
    dropout: float = 0.1       # Dropout probability for regularizing embeddings, attention, and residual connections

    def __post_init__(self):
        assert self.embedding_dim % self.num_heads == 0, (
            f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
        )

    @property
    def head_dim(self) -> int:
        """Dimensionality of each attention head (d_k)."""
        return self.embedding_dim // self.num_heads


# Default global configuration instance
default_config = MiniGPTConfig()

# Top-level convenient access
batch_size = default_config.batch_size
block_size = default_config.block_size
vocab_size = default_config.vocab_size
embedding_dim = default_config.embedding_dim
num_heads = default_config.num_heads
num_layers = default_config.num_layers
dropout = default_config.dropout
