# MiniGPT Project Log

This document records the work completed on MiniGPT, in the order it was built. It explains what was done, how each component works, and why it was designed this way, using simple English.

---

## Phase 1A: Dataset Preparation and Word-Level Tokenization

### 1. Dataset Loading and Inspection
- **What was done**: We connected to Hugging Face to load the `roneneldan/TinyStories` dataset. We inspected its structure, split sizes, column names, story lengths, and character properties.
- **How it works**: The dataset contains two splits: a training split with 2,119,719 stories and a validation split with 21,990 stories. Each example is a single text column containing a short story. Hugging Face uses memory-mapped files on disk, so we can access stories without loading the entire dataset into computer memory all at once.
- **Why**: TinyStories uses simple English appropriate for 3- to 4-year-olds with clean grammar and consistent narrative flow. This allows a small language model to learn meaningful sentence structures without needing billions of parameters. Inspecting the data first ensured we understood story lengths, punctuation patterns, and character sets before writing tokenization logic.

### 2. Text Preprocessing
- **What was done**: We created cleaning and normalization functions in `data/preprocess.py`.
- **How it works**: Text is cleaned using Unicode normalization (NFKC) to keep quotation marks and hyphens consistent. Extra spaces are collapsed, but sentence capitalization and punctuation marks are carefully preserved. A regular expression (`r"\w+|[^\w\s]"`) separates words and treats each punctuation mark (like `.`, `,`, `!`, `?`, `"`, `'`) as its own standalone token. A companion detokenizer puts tokens back into readable text without awkward spaces before punctuation.
- **Why**: In language models, punctuation defines sentence boundaries, pauses, and syntax. If punctuation is stripped, the model cannot learn where sentences end. Keeping capitalization helps the model recognize proper names (like Lily or Timmy) and the starts of sentences.

### 3. Word-Level Tokenizer and Vocabulary
- **What was done**: We built a custom `WordTokenizer` from scratch in `tokenizer/word_tokenizer.py` without using any external tokenizer libraries.
- **How it works**:
  - The tokenizer assigns four reserved control tokens to the lowest integer IDs:
    - `<PAD>` = 0 (for padding batches to equal length)
    - `<UNK>` = 1 (for unknown words not seen during training)
    - `<EOS>` = 2 (marks the end of a story)
    - `<BOS>` = 3 (marks the beginning of a story)
  - The vocabulary was built using only stories from the training split. Words appearing at least twice were retained, producing a vocabulary of exactly 8,016 unique tokens.
  - The tokenizer maintains two lookup dictionaries: `token_to_id` (word to number) and `id_to_token` (number to word).
  - The vocabulary was saved to `tokenizer/vocab.json` so it can be reloaded instantly.
- **Why**: Building the vocabulary from training data only prevents "data leakage"—which happens when information from the validation set accidentally influences the model's setup. Reserving fixed IDs for special tokens ensures compatibility with PyTorch embedding layers.

---

## Phase 1B: Data Batching Pipeline

### 1. Project Configuration (`config.py`)
- **What was done**: We created `config.py` to hold all project settings in one central place.
- **How it works**: It defines standard settings:
  - `batch_size = 32`: The number of stories processed together in parallel.
  - `block_size = 128`: The maximum number of tokens in an input sequence (the context window).
  - `vocab_size = 8016`: The number of tokens in our tokenizer vocabulary.
  - `embedding_dim = 256`: The vector size for representing words.
  - `num_heads = 4`: The number of attention heads.
  - `num_layers = 4`: The number of Transformer blocks.
  - `dropout = 0.1`: The regularization rate.
- **Why**: Putting all hyperparameters into one central file avoids hardcoding numbers across multiple scripts. If we want to change the context length or batch size later, we only change it in one place.

### 2. Story Filtering and Boundary Preservation (`data/dataset.py`)
- **What was done**: We built `StoryDataset` and the `get_batch(split)` function in `data/dataset.py`.
- **How it works**:
  - Stories are loaded from the requested split (`train` or `val`).
  - Each story is encoded into integer token IDs with `<BOS>` added at the start and `<EOS>` added at the end.
  - Any story with fewer than `block_size + 1` (129) tokens is filtered out because it is too short to supply a complete training window.
  - Each story is kept as an independent list of tokens. Stories are never glued together.
- **Why**: Gluing unrelated stories together would teach the model false connections between the end of one story and the beginning of another. Keeping stories separate ensures the model only learns coherent narrative patterns.

### 3. Autoregressive Batch Generation (`get_batch`)
- **What was done**: We implemented `get_batch(split)` to continuously create training batches of inputs (`x`) and targets (`y`).
- **How it works**:
  - When called with `"train"` or `"val"`, it selects random stories from that split.
  - For each selected story, it picks a random starting position `start_idx` between `0` and `len(story) - (block_size + 1)`.
  - It slices out `block_size + 1` (129) consecutive tokens.
  - It sets input `x` to the first 128 tokens (`slice[:-1]`).
  - It sets target `y` to the last 128 tokens (`slice[1:]`).
  - It stacks 32 such examples into PyTorch `torch.long` tensors.
  - `x` has shape `(32, 128)` and `y` has shape `(32, 128)`.
  - Target `y` is shifted by exactly one position to the right relative to `x`.
- **Why**: A language model learns by guessing the next token. If input `x` has tokens at positions `[0, 1, 2]`, target `y` has tokens at positions `[1, 2, 3]`. By feeding this pair into the model, the model learns to predict what word comes after every single position in parallel.

### 4. Automated Testing (`tests/test_data_pipeline.py`)
- **What was done**: We wrote a unit test suite to verify the data pipeline.
- **How it works**: Eight unit tests check that:
  - Input `x` and target `y` both have shape `(32, 128)`.
  - Tensors use `torch.long` integer data types.
  - `y` is shifted by exactly one position relative to `x` across all batch items.
  - All sampled windows come from within a single story, with zero cross-story blending.
  - Training and validation datasets remain completely separate.
  - Stories shorter than `block_size + 1` are filtered out.
  - BOS and EOS tokens are placed strictly at the story ends and are never duplicated.
  - Invalid split names raise a clear error.
- **Why**: Automated tests catch bugs like off-by-one indexing errors, incorrect tensor dimensions, or accidental data leakage before any model is built.

---

## GPT Architecture

### 1. Token and Positional Embeddings (`model/embeddings.py`)
- **What was done**: We implemented `GPTEmbeddings` in `model/embeddings.py`.
- **How it works**:
  - It creates two PyTorch lookup tables:
    1. A token embedding table of shape `(vocab_size, embedding_dim)` = `(8016, 256)`.
    2. A learned positional embedding table of shape `(block_size, embedding_dim)` = `(128, 256)`.
  - When given a batch of integer token IDs with shape `(batch_size, sequence_length)` (e.g. `(32, 128)`):
    - Each token ID is looked up in the token table to get a 256-dimensional vector.
    - Each position index from `0` to `sequence_length - 1` is looked up in the position table to get a 256-dimensional vector.
    - The token vector and positional vector are added together element-by-element.
    - A dropout layer is applied to help prevent the model from memorizing exact positions.
  - The output is a float tensor of shape `(32, 128, 256)`.
- **Why**:
  - Neural networks cannot perform mathematical operations directly on integer IDs (like token 11 or 7). Token embeddings give each word a continuous vector representation where semantic relationships can be learned.
  - Self-attention processes all words in a set at once and has no built-in sense of order. Without positional embeddings, the model cannot tell the difference between "The cat chased the dog" and "The dog chased the cat". Positional embeddings give each token an explicit stamp of its position in the story.
- **Testing (`tests/test_embeddings.py`)**:
  - Verified output shape `(32, 128, 256)` and `torch.float32` data type.
  - Verified variable sequence lengths ($T = 1, 5, 128$) are accepted.
  - Verified sequence lengths exceeding `block_size` trigger an error.
  - Verified that evaluation mode (`eval()`) turns off dropout for deterministic results.

---

### 2. Scaled Dot-Product Multi-Head Causal Self-Attention (`model/attention.py`)
- **What was done**: We implemented `MultiHeadCausalSelfAttention` in `model/attention.py`.
- **What self-attention does**: Self-attention allows each word in a sentence to look at other words in the same sentence and gather relevant context. For example, in the phrase "The rabbit ran because it was scared", self-attention allows the pronoun "it" to focus on "rabbit" so the model knows what "it" refers to.
- **Why Q, K, and V are used**:
  - Each token is transformed into three different vectors using three separate learnable linear projections (`q_proj`, `k_proj`, `v_proj`):
    1. **Query ($Q$)**: What the current word is asking for (like searching for a subject or adjective).
    2. **Key ($K$)**: The label or identity of the word being searched.
    3. **Value ($V$)**: The actual information payload transferred if a Query and Key match.
  - Using three separate projections allows the model to learn different representations for searching ($Q$), matching ($K$), and sending information ($V$).
- **How attention scores and softmax work**:
  - For every pair of tokens, we calculate how well the Query matches the Key using a matrix multiplication: $Q \times K^T$.
  - This produces a score matrix of shape `(batch_size, num_heads, sequence_length, sequence_length)` = `(32, 4, 128, 128)`.
  - We apply `softmax` along the last dimension. Softmax turns raw scores into positive probabilities that sum to 1.0 along each row.
  - Finally, we multiply these probabilities by $V$ to compute a weighted sum of the values.
- **Why scaling is needed**:
  - The raw dot product between two 64-dimensional vectors grows with the vector length, leading to large numbers. Large inputs make the softmax curve very flat at the extremes, causing gradients to become tiny (vanishing gradients).
  - Dividing the scores by $\sqrt{\text{head\_dim}} = \sqrt{64} = 8$ keeps the variance stable at 1.0, keeping gradient flow healthy during learning.
- **Why causal masking is needed**:
  - MiniGPT is a decoder-only language model that predicts the next token. When looking at position $t$, it must only look at past words (positions $\le t$).
  - It must never look at future words (positions $> t$).
  - We create a lower-triangular mask where future positions have value 0. Before softmax, future positions are replaced with negative infinity (`-inf`). Because $e^{-\infty} = 0$, future words get an attention probability of exactly 0.0.
- **How four heads are formed and combined**:
  - The 256-dimensional vector is split into 4 independent heads of 64 dimensions each.
  - Each head performs self-attention independently in parallel. This allows one head to focus on grammatical syntax while another head focuses on character names or verbs.
  - After attention, the outputs of all 4 heads are concatenated back into a 256-dimensional vector, and a final linear layer (`out_proj`) blends them together.
- **Important tensor shapes**:
  - Input: `(B, T, 256)`
  - Projected Q, K, V: `(B, 4, T, 64)`
  - Attention scores / weights: `(B, 4, T, T)`
  - Weighted Value output: `(B, 4, T, 64)`
  - Combined & projected output: `(B, T, 256)`
- **Testing (`tests/test_attention.py`)**:
  - Output shape: Verified shape is `(32, 128, 256)` with `torch.float32`.
  - Variable lengths: Verified execution for sequence lengths $T = 1, 16, 64, 128$.
  - Oversized inputs: Verified sequences longer than 128 trigger an assertion error.
  - Causal weights check: Verified every upper-triangular position is strictly 0.0, and rows sum to 1.0.
  - Future invariance check: Verified that changing future tokens does not change earlier output vectors.
  - Modes: Verified eval mode is deterministic and train mode supports dropout.
  - Gradients: Verified backpropagation produces valid non-zero gradients on all weights.
  - Multi-head config: Verified 4 heads with 64 dimensions each.
  - All 9 unit tests passed successfully.

---

### 3. Position-Wise Feed-Forward Network (`model/feedforward.py`)
- **What was done**: We implemented `FeedForward` in `model/feedforward.py`.
- **What the feed-forward network does**:
  - It applies a two-layer multi-layer perceptron (MLP) independently to each token position:
    $$\text{FFN}(x) = \text{Dropout}\Big(\text{Linear}_{1024 \to 256}\big(\text{GELU}(\text{Linear}_{256 \to 1024}(x))\big)\Big)$$
- **Why it is needed after self-attention**:
  - Self-attention is a *communication* mechanism: it lets tokens exchange information and blend features across time steps. But attention itself does not perform any non-linear transformation on individual token features.
  - The feed-forward network is the *computation* and *memory* mechanism: it processes the information collected by attention, creates complex non-linear combinations of features, and acts as a key-value store where factual knowledge and linguistic associations are retained.
- **Why the 4x expansion is used**:
  - Expanding the vector dimension four-fold ($256 \to 1024$) provides a high-dimensional latent space where patterns and features can be separated and transformed before being projected back down to 256 dimensions.
- **Why GELU activation is used**:
  - The Gaussian Error Linear Unit (GELU) weights inputs by how likely they are to be positive under a Gaussian distribution. Unlike standard ReLU (which hard-zeros all negative values, causing "dead neurons"), GELU provides smooth non-zero gradients everywhere, allowing more stable optimization in GPT models.
- **Important tensor shapes**:
  - Input: `(B, T, 256)`
  - Expanded hidden layer: `(B, T, 1024)`
  - After GELU: `(B, T, 1024)`
  - Projected output: `(B, T, 256)`
  - After Dropout: `(B, T, 256)`
- **Testing (`tests/test_feedforward.py`)**:
  - Preserved output shape: Verified $(32, 128, 256) \to (32, 128, 256)$.
  - Correct dtype: Verified `torch.float32`.
  - Variable lengths: Verified execution for sequence lengths $T = 1, 16, 64, 128$.
  - 4x expansion: Verified intermediate hidden dimension expands to exactly 1024.
  - Gradient flow: Verified backpropagation computes non-zero gradients through both `fc1` and `fc2`.
  - Dropout behavior: Verified eval mode is strictly deterministic, while training mode exhibits stochastic dropout masking.
  - Invalid inputs: Verified invalid channel dimensions trigger an assertion error.
  - All 7 unit tests passed successfully (28/28 total suite tests passed).

---

### 4. Experimental Text Generation (`generate.py`)
- **What was done**: We created an end-to-end generation script (`generate.py`) that connects all components implemented so far (`GPTEmbeddings`, `MultiHeadCausalSelfAttention`, and `FeedForward`) and demonstrates autoregressive text generation from a prompt.
- **Loading the vocabulary**:
  - The script reloads the 8,016-token vocabulary from `tokenizer/vocab.json` using `WordTokenizer.load()`.
  - The vocabulary size is passed into the model so its output layer can produce scores for every word in the vocabulary.
- **The experimental model (`MiniGPTDemo`)**:
  - Connects:
    1. `GPTEmbeddings`: Converts token IDs into 256-dimensional token and positional embedding vectors.
    2. `MultiHeadCausalSelfAttention`: Allows each token to gather context from past tokens and itself.
    3. `FeedForward`: Non-linearly processes each token's representation independently.
    4. `output_head`: A linear layer mapping from 256 embedding dimensions to 8,016 vocabulary logits.
  - Residual connections are used between the attention and feed-forward stages ($x = x + \text{Attention}(x)$ and $x = x + \text{FFN}(x)$).
  - The model uses freshly initialized random weights and has not been trained yet.
- **Autoregressive text generation process**:
  - The prompt is converted into integer token IDs with `<BOS>` at the beginning.
  - Generation proceeds one token at a time in a loop:
    1. The running sequence is fed into the model.
    2. The model outputs logits of shape `(batch_size, sequence_length, vocab_size)`.
    3. The logits at the final position `[:, -1, :]` are extracted because they represent the prediction for the next word.
    4. Softmax converts the logits into a probability distribution over the 8,016 tokens.
    5. `torch.multinomial()` randomly samples one token ID based on these probabilities.
    6. The sampled token ID is appended to the sequence.
  - This is called **autoregressive** generation because every newly generated token becomes part of the input context for the next prediction.
- **Decoding back to text**:
  - The full sequence of token IDs is passed to `tokenizer.decode()` with `skip_special_tokens=True` to reconstruct clean, readable text.
- **Experimental output**:
  - Tested with the prompt `"Lily and Timmy went to the park"`.
  - Input IDs: `[3, 26, 6, 76, 62, 8, 7, 104]` (8 tokens).
  - Generated 25 new tokens: `[1424, 868, 621, 1083, 1152, 735, 1269, 1148, 4446, 734, 150, 4843, 310, 891, 1530, 2307, 1756, 1761, 882, 36, 19, 2197, 9, 396, 2125]`.
  - Output text: `"Lily and Timmy went to the park mechanic decorated net charge Linda wash diamonds knock Rrrr bench L glimmering visited Slowly toddlers stubbed determination peculiar progress broken they wrapper a Ice sleepy"`.
- **Understanding the result**:
  - The generated words are grammatically random because the model weights have not been trained yet.
  - However, this experiment successfully verified the complete mechanical pipeline: loading the saved vocabulary, tokenizing user prompts, running the tensor forward pass, computing vocabulary logits, sampling with softmax, autoregressive sequence appending, and detokenizing back to text.
