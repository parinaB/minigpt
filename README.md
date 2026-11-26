# MiniGPT

MiniGPT is an educational, step-by-step implementation of a GPT-style autoregressive language model built from scratch using Python and PyTorch.

---

## Current Status: Phase 1A Complete

**Phase 1A: Dataset Preparation & Word-Level Tokenization**
- [x] Hugging Face `roneneldan/TinyStories` dataset integration and streaming support.
- [x] Full dataset inspection (splits, columns, counts, samples, text structure, character frequencies).
- [x] Non-destructive text preprocessing and punctuation preservation.
- [x] Pure Python `WordTokenizer` from scratch (zero tokenizer dependencies).
- [x] Special tokens management (`<PAD>`=0, `<UNK>`=1, `<EOS>`=2, `<BOS>`=3).
- [x] Bidirectional mappings (`token_to_id`, `id_to_token`).
- [x] Vocabulary statistics and frequency distribution.
- [x] Round-trip encoding and decoding with punctuation detokenization.
- [x] Strict train/validation separation preventing vocabulary leakage.
- [x] Formal technical decision log in `decision.md`.

---

## Project Structure

```text
.
├── data/
│   ├── __init__.py
│   ├── load_dataset.py       # Helper functions to load TinyStories from Hugging Face
│   ├── inspect_dataset.py    # Deep inspection of splits, lengths, punctuation, and characters
│   └── preprocess.py         # Text cleaning, regex tokenization, and detokenization
├── tokenizer/
│   ├── __init__.py
│   └── word_tokenizer.py     # Pure Python WordTokenizer implementation
├── decision.md               # Technical decision log recording rationale and trade-offs
├── demo_phase1a.py           # End-to-end demonstration script for Phase 1A
├── requirements.txt          # Minimal Python dependencies
└── README.md                 # Project documentation
```

---

## Setup & Quickstart

### 1. Environment Setup

Create a virtual environment and install the required dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Inspect the Dataset

Run the dataset inspection script to analyze the TinyStories corpus:

```bash
python data/inspect_dataset.py
```

This displays:
- Available splits (`train`: 2,119,719 stories; `validation`: 21,990 stories).
- Features schema (`{'text': Value('string')}`).
- Sample stories from both splits.
- Character, whitespace, and punctuation frequency distributions.

### 3. Run the Tokenizer Unit Demonstration

Run the tokenizer module directly for a self-contained demonstration:

```bash
python tokenizer/word_tokenizer.py
```

### 4. Run the Full Phase 1A End-to-End Pipeline

Run the comprehensive Phase 1A demo:

```bash
python demo_phase1a.py
```

---

## Key Technical Decisions

See [`decision.md`](decision.md) for full details:
1. **Dataset Choice**: `TinyStories` provides coherent narrative structure with child-level vocabulary, enabling small models to learn meaningful grammar.
2. **Leakage Prevention**: The vocabulary is fitted exclusively on the `train` split. The `validation` split is never used for vocabulary building.
3. **Punctuation Preservation**: Punctuation symbols (`.`, `,`, `!`, `?`, `"`, `'`, `-`) are preserved as individual tokens rather than stripped, preserving sentence rhythm and syntax.
4. **Special Tokens**: Contiguous low-index IDs (`<PAD>`: 0, `<UNK>`: 1, `<EOS>`: 2, `<BOS>`: 3) ensure standard integration with PyTorch embeddings and loss masking.
