"""
word_tokenizer.py

A pure Python word-level tokenizer built from scratch for MiniGPT Phase 1A.

Features:
- Preserves punctuation marks as separate tokens.
- Manages special control tokens: <PAD> (0), <UNK> (1), <EOS> (2), <BOS> (3).
- Builds vocabulary strictly on training data with optional frequency filtering.
- Provides bidirectional token <-> integer ID mappings.
- Encodes strings to integer sequences and decodes integer sequences back to readable text.
- Generates detailed token frequency and vocabulary statistics.
- Avoids train/validation leakage.
"""

import os
import sys
import json
from collections import Counter
from typing import List, Dict, Optional, Iterable, Tuple, Any

# Ensure project root is in sys.path when running script directly
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data.preprocess import tokenize_words, detokenize_words


class WordTokenizer:
    """
    A standalone word-level tokenizer with special token management,
    frequency filtering, and detokenization.
    """

    # Special token strings
    PAD_TOKEN = "<PAD>"  # Padding token (for batching)
    UNK_TOKEN = "<UNK>"  # Out-of-vocabulary unknown token
    EOS_TOKEN = "<EOS>"  # End-of-sequence token (end of story)
    BOS_TOKEN = "<BOS>"  # Beginning-of-sequence token (start of story)

    def __init__(self, lowercase: bool = False):
        """
        Initialize an empty tokenizer.

        Args:
            lowercase (bool): If True, tokenizes in lowercase. Defaults to False.
        """
        self.lowercase = lowercase
        
        # Reserved special tokens mapped to initial indices
        self.special_tokens = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.EOS_TOKEN,
            self.BOS_TOKEN,
        ]
        
        # Explicit special token IDs
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.eos_token_id = 2
        self.bos_token_id = 3

        # Mappings
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        
        # Token frequency statistics
        self.token_counts: Counter = Counter()
        self.total_tokens_seen: int = 0
        self.raw_unique_tokens: int = 0

        # Initialize special token mappings
        self._init_special_tokens()

    def _init_special_tokens(self):
        """Register the reserved special tokens."""
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(self.special_tokens)}

    def build_vocab(
        self,
        texts: Iterable[str],
        min_freq: int = 1,
        max_vocab_size: Optional[int] = None,
    ) -> "WordTokenizer":
        """
        Builds the vocabulary from an iterable of training texts.

        IMPORTANT: Always pass only the TRAINING split to avoid validation leakage!

        Args:
            texts: Iterable of raw story strings.
            min_freq: Minimum number of times a token must occur to be included in the vocab.
                      Tokens with fewer occurrences will map to <UNK> during encoding.
            max_vocab_size: Maximum total vocabulary size (including special tokens).
                            If specified, keeps the top most frequent tokens.

        Returns:
            self: The fitted WordTokenizer instance.
        """
        self.token_counts = Counter()
        self.total_tokens_seen = 0

        print(f"Tokenizing texts and counting frequencies (lowercase={self.lowercase})...")
        for text in texts:
            tokens = tokenize_words(text, lowercase=self.lowercase)
            self.total_tokens_seen += len(tokens)
            self.token_counts.update(tokens)

        self.raw_unique_tokens = len(self.token_counts)
        print(f"Processed {self.total_tokens_seen:,} total tokens across {self.raw_unique_tokens:,} unique raw tokens.")

        # Re-initialize special tokens
        self._init_special_tokens()
        next_id = len(self.special_tokens)

        # Sort candidate tokens by frequency (descending), then alphabetically for tie-breaking
        sorted_tokens = sorted(
            self.token_counts.items(),
            key=lambda item: (-item[1], item[0])
        )

        # Filter by min_freq
        filtered_tokens = [tok for tok, count in sorted_tokens if count >= min_freq]

        # Apply max_vocab_size limit if specified
        if max_vocab_size is not None:
            max_words = max_vocab_size - len(self.special_tokens)
            filtered_tokens = filtered_tokens[:max_words]

        # Assign integer IDs
        for tok in filtered_tokens:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = next_id
                self.id_to_token[next_id] = tok
                next_id += 1

        print(f"Vocabulary successfully built! Final vocabulary size: {len(self.token_to_id):,}")
        return self

    @property
    def vocab_size(self) -> int:
        """Returns the current total vocabulary size (including special tokens)."""
        return len(self.token_to_id)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """
        Converts a text string into a list of integer token IDs.

        Tokens not found in the learned vocabulary are automatically mapped to <UNK> (ID 1).

        Args:
            text: Input text string.
            add_bos: If True, prepends the <BOS> token ID (3).
            add_eos: If True, appends the <EOS> token ID (2).

        Returns:
            List[int]: Sequence of integer token IDs.
        """
        tokens = tokenize_words(text, lowercase=self.lowercase)
        token_ids: List[int] = []

        if add_bos:
            token_ids.append(self.bos_token_id)

        for token in tokens:
            # Map unseen words to <UNK> token ID
            token_id = self.token_to_id.get(token, self.unk_token_id)
            token_ids.append(token_id)

        if add_eos:
            token_ids.append(self.eos_token_id)

        return token_ids

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Converts a list of integer token IDs back into readable text.

        Args:
            token_ids: List of integer IDs to decode.
            skip_special_tokens: If True, excludes <PAD>, <UNK>, <EOS>, <BOS> from output.

        Returns:
            str: Detokenized human-readable text.
        """
        tokens: List[str] = []
        special_ids = {
            self.pad_token_id,
            self.unk_token_id,
            self.eos_token_id,
            self.bos_token_id,
        }

        for idx in token_ids:
            if skip_special_tokens and idx in special_ids:
                continue
            token_str = self.id_to_token.get(idx, self.UNK_TOKEN)
            tokens.append(token_str)

        return detokenize_words(tokens)

    def get_vocab_stats(self, top_n: int = 20) -> Dict[str, Any]:
        """
        Returns a dictionary of key statistics regarding the vocabulary and training tokens.
        """
        most_common = self.token_counts.most_common(top_n)
        return {
            "total_tokens_processed": self.total_tokens_seen,
            "raw_unique_tokens": self.raw_unique_tokens,
            "vocab_size": self.vocab_size,
            "num_special_tokens": len(self.special_tokens),
            "top_tokens": most_common,
        }

    def print_vocab_stats(self, top_n: int = 20):
        """Prints formatted vocabulary statistics."""
        stats = self.get_vocab_stats(top_n=top_n)
        print("=" * 60)
        print("TOKENIZER VOCABULARY STATISTICS")
        print("=" * 60)
        print(f"Total tokens processed: {stats['total_tokens_processed']:,}")
        print(f"Raw unique tokens:      {stats['raw_unique_tokens']:,}")
        print(f"Final vocabulary size:  {stats['vocab_size']:,} (including {stats['num_special_tokens']} special tokens)")
        print("\nSpecial Token Mappings:")
        for tok in self.special_tokens:
            print(f"  {tok:<7} -> ID {self.token_to_id[tok]}")
        
        print(f"\nTop {top_n} Most Frequently Occurring Tokens:")
        for rank, (tok, count) in enumerate(stats["top_tokens"], start=1):
            pct = (count / stats["total_tokens_processed"] * 100) if stats["total_tokens_processed"] > 0 else 0
            print(f"  #{rank:>2}: {tok!r:<12} | Count: {count:>10,} ({pct:5.2f}%) | ID: {self.token_to_id.get(tok, 'N/A')}")
        print("=" * 60)

    def save(self, filepath: str):
        """Saves the vocabulary mappings and configuration to a JSON file."""
        data = {
            "lowercase": self.lowercase,
            "token_to_id": self.token_to_id,
            "special_tokens": self.special_tokens,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Tokenizer saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "WordTokenizer":
        """Loads a tokenizer from a saved JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        tokenizer = cls(lowercase=data.get("lowercase", False))
        tokenizer.token_to_id = data["token_to_id"]
        tokenizer.id_to_token = {int(idx): tok for tok, idx in tokenizer.token_to_id.items()}
        tokenizer.special_tokens = data.get(
            "special_tokens",
            [cls.PAD_TOKEN, cls.UNK_TOKEN, cls.EOS_TOKEN, cls.BOS_TOKEN]
        )
        return tokenizer


if __name__ == "__main__":
    # Standalone verification with sample sentences
    corpus = [
        "One day, a little girl named Lily found a needle in her room.",
        "She knew it was difficult to play with it because it was sharp.",
        "Lily wanted to share the needle with her friend Timmy.",
        "Timmy was excited and said, 'Let us be careful!'",
        "They placed the needle on the table and smiled happily.",
    ]
    
    print("Building WordTokenizer on sample corpus...")
    tokenizer = WordTokenizer(lowercase=False)
    tokenizer.build_vocab(corpus, min_freq=1)
    tokenizer.print_vocab_stats(top_n=10)

    test_sentence = "Lily said, 'Let us be careful with the needle!' But Max had an unknown toy."
    print("\nDemonstrating Encoding:")
    print(f"Input sentence: {test_sentence!r}")
    
    encoded_ids = tokenizer.encode(test_sentence, add_bos=True, add_eos=True)
    print(f"Encoded IDs: {encoded_ids}")
    
    # Show token-by-token alignment
    tokens = tokenize_words(test_sentence)
    print("\nToken -> ID alignment (including special tokens and <UNK>):")
    print(f"  <BOS> -> {tokenizer.bos_token_id}")
    for tok in tokens:
        tid = tokenizer.token_to_id.get(tok, tokenizer.unk_token_id)
        status = " (OOV -> <UNK>)" if tid == tokenizer.unk_token_id else ""
        print(f"  {tok!r:<12} -> ID {tid}{status}")
    print(f"  <EOS> -> {tokenizer.eos_token_id}")

    print("\nDemonstrating Decoding:")
    decoded_skip = tokenizer.decode(encoded_ids, skip_special_tokens=True)
    decoded_with_special = tokenizer.decode(encoded_ids, skip_special_tokens=False)
    print(f"Decoded (skip_special_tokens=True) : {decoded_skip!r}")
    print(f"Decoded (skip_special_tokens=False): {decoded_with_special!r}")
