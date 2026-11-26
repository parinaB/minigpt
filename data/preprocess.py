"""
preprocess.py

Provides text normalization, regex-based tokenization, and detokenization routines
for MiniGPT Phase 1A.

Why this is needed:
- Decouples raw text preparation from vocabulary tracking.
- Ensures consistent token extraction across training, validation, and inference.
- Preserves punctuation as separate tokens without destroying sentence syntax.
"""

import re
import unicodedata
from typing import List

# Regular expression to match words OR individual punctuation marks:
# \w+      : sequence of alphanumeric characters (words/numbers)
# [^\w\s]  : any single character that is neither alphanumeric nor whitespace (punctuation)
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")

# Punctuation characters that typically should NOT have a space preceding them when detokenizing
NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "]", "}", "”", "’", "%"}
NO_SPACE_AFTER = {"(", "[", "{", "“", "‘", "$", "#"}


def clean_text(text: str) -> str:
    """
    Applies minimal, non-destructive normalization to raw story text:
    1. Unicode NFKC normalization (standardizes characters like curved quotes / hyphens).
    2. Strips leading and trailing whitespace.
    3. Collapses multiple spaces within a line while preserving paragraph breaks.
    """
    if not text:
        return ""
    
    # Standardize unicode characters
    text = unicodedata.normalize("NFKC", text)
    
    # Collapse multiple consecutive horizontal spaces into a single space
    text = re.sub(r"[ \t]+", " ", text)
    
    # Normalize more than two consecutive newlines into two newlines (paragraph boundary)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    return text.strip()


def tokenize_words(text: str, lowercase: bool = False) -> List[str]:
    """
    Tokenizes text into a list of word and punctuation tokens.

    Args:
        text (str): Input story text.
        lowercase (bool): If True, converts tokens to lowercase.
                          Defaults to False to preserve proper grammar and capitalization.

    Returns:
        List[str]: List of token strings.
    """
    cleaned = clean_text(text)
    if lowercase:
        cleaned = cleaned.lower()
    
    return TOKEN_PATTERN.findall(cleaned)


def detokenize_words(tokens: List[str]) -> str:
    """
    Reconstructs readable text from a list of tokens.
    Handles punctuation spacing rules so punctuation does not have awkward leading spaces.

    Args:
        tokens (List[str]): List of token strings.

    Returns:
        str: Formatted human-readable text.
    """
    if not tokens:
        return ""

    result = []
    in_double_quote = False
    in_single_quote = False
    
    for i, token in enumerate(tokens):
        if not result:
            result.append(token)
            if token == '"':
                in_double_quote = True
            elif token == "'":
                in_single_quote = True
            continue

        prev_token = tokens[i - 1]

        # Handle contractions like didn't -> didn + ' + t or Lily's -> Lily + ' + s
        if token == "'" and prev_token.isalnum():
            result.append(token)
            continue
        if prev_token == "'" and i >= 2 and tokens[i - 2].isalnum():
            result.append(token)
            continue

        # Handle double quotation marks toggling
        if token == '"':
            if in_double_quote:
                result.append(token)
                in_double_quote = False
            else:
                result.append(" " + token)
                in_double_quote = True
            continue

        # Handle single quotation marks toggling (when not a contraction)
        if token == "'":
            if in_single_quote:
                result.append(token)
                in_single_quote = False
            else:
                result.append(" " + token)
                in_single_quote = True
            continue

        # Check spacing rules for punctuation
        if token in NO_SPACE_BEFORE:
            result.append(token)
        elif (
            prev_token in NO_SPACE_AFTER
            or (prev_token == '"' and in_double_quote)
            or (prev_token == "'" and in_single_quote)
        ):
            result.append(token)
        else:
            result.append(" " + token)

    return "".join(result)


if __name__ == "__main__":
    sample = 'One day, Lily said, "I didn\'t see that!" She ran away happily.'
    print("Original text:")
    print(sample)
    
    tokens = tokenize_words(sample)
    print("\nTokenized tokens:")
    print(tokens)
    
    reconstructed = detokenize_words(tokens)
    print("\nDetokenized text:")
    print(reconstructed)
    assert reconstructed == sample, f"Mismatch: {reconstructed!r} != {sample!r}"
    print("\nSelf-test assertion passed: clean round-trip!")
