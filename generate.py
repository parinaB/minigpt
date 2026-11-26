"""
generate.py

Demonstration of autoregressive token generation using MiniGPT components implemented so far:
- GPTEmbeddings (model/embeddings.py)
- MultiHeadCausalSelfAttention (model/attention.py)
- FeedForward (model/feedforward.py)
- WordTokenizer (tokenizer/word_tokenizer.py)

Note: This model uses randomly initialized weights and has not been trained yet.
It demonstrates the mechanics of the forward pass, softmax, multinomial sampling,
and autoregressive decoding.
"""

import os
import sys
import torch
import torch.nn as nn

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from model.embeddings import GPTEmbeddings
from model.attention import MultiHeadCausalSelfAttention
from model.feedforward import FeedForward
from tokenizer.word_tokenizer import WordTokenizer


class MiniGPTDemo(nn.Module):
    """
    A lightweight experimental model connecting:
    Token + Positional Embeddings -> Self-Attention -> Feed-Forward -> Output Head.
    """

    def __init__(
        self,
        vocab_size: int = 8016,
        embedding_dim: int = 256,
        num_heads: int = 4,
        block_size: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size

        # 1. Token and Positional Embeddings
        self.embedding = GPTEmbeddings(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            block_size=block_size,
            dropout=dropout,
        )

        # 2. Multi-Head Causal Self-Attention
        self.attention = MultiHeadCausalSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            block_size=block_size,
            dropout=dropout,
        )

        # 3. Position-wise Feed-Forward Network
        self.feedforward = FeedForward(
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        # 4. Vocabulary prediction head mapping embedding_dim to vocabulary logits
        self.output_head = nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        idx: (B, T) LongTensor of token IDs
        returns: (B, T, vocab_size) FloatTensor of unnormalized logits
        """
        x = self.embedding(idx)           # (B, T, C)
        x = x + self.attention(x)         # (B, T, C) with residual connection
        x = x + self.feedforward(x)       # (B, T, C) with residual connection
        logits = self.output_head(x)      # (B, T, vocab_size)
        return logits


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int = 30,
    block_size: int = 128,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Autoregressively generates new tokens using softmax and multinomial sampling.

    Args:
        model: PyTorch model returning logits of shape (B, T, vocab_size).
        idx: Initial prompt token IDs of shape (B, T).
        max_new_tokens: Number of new tokens to generate.
        block_size: Maximum context window length.
        temperature: Softmax temperature (higher = more random, lower = more peaky).

    Returns:
        torch.Tensor: Extended token IDs of shape (B, T + max_new_tokens).
    """
    model.eval()

    for _ in range(max_new_tokens):
        # Crop context to the last block_size tokens if sequence exceeds block_size
        idx_cond = idx[:, -block_size:]

        # Forward pass to get predictions for next token
        logits = model(idx_cond)          # (B, T, vocab_size)

        # Extract logits at the final time-step
        logits = logits[:, -1, :]         # (B, vocab_size)

        # Apply temperature scaling
        if temperature > 0 and temperature != 1.0:
            logits = logits / temperature

        # Convert logits to probability distribution
        probabilities = torch.softmax(logits, dim=-1)

        # Sample next token from the multinomial distribution
        next_token = torch.multinomial(probabilities, num_samples=1)  # (B, 1)

        # Append newly sampled token to running sequence
        idx = torch.cat((idx, next_token), dim=1)

    return idx


def main():
    torch.manual_seed(42)

    # 1. Load existing vocabulary from tokenizer/vocab.json
    vocab_path = os.path.join(project_root, "tokenizer", "vocab.json")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}")

    tokenizer = WordTokenizer.load(vocab_path)
    vocab_size = tokenizer.vocab_size

    # 2. Build model using existing components
    model = MiniGPTDemo(vocab_size=vocab_size)

    # 3. Prompt setup
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time, there was a"

    # 4. Encode prompt into integer token IDs
    input_ids = tokenizer.encode(prompt, add_bos=True)
    input_tensor = torch.tensor([input_ids], dtype=torch.long)

    # 5. Autoregressively generate tokens
    output = generate(model, input_tensor, max_new_tokens=25, block_size=128)

    # 6. Decode generated token sequence back into text
    generated_text = tokenizer.decode(output[0].tolist(), skip_special_tokens=True)

    print("=" * 70)
    print("MiniGPT Experimental Token Generation Demo (Untrained Random Weights)")
    print("=" * 70)
    print(f"Prompt:            {prompt}")
    print(f"Input IDs:         {input_ids}")
    print(f"Total IDs:         {len(output[0].tolist())} tokens")
    print("-" * 70)
    print("Generated Text:")
    print(generated_text)
    print("=" * 70)


if __name__ == "__main__":
    main()
