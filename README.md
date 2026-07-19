# Transformer From Scratch

Building a small GPT-style language model in pure PyTorch — no `nn.Transformer`, no
`nn.MultiheadAttention`, no shortcuts. Every core piece (attention, multi-head attention,
positional encodings, the training loop, KV-cached generation) is written and explained
from first principles.

This README doubles as a blog post: each milestone below gets a section explaining the
math in plain language before the code that implements it.

## Roadmap

| Milestone | What gets built | Status |
|-----------|----------------|--------|
| **M1** | Scaled dot-product self-attention (single head) with causal masking + tests | ✅ Done |
| **M2** | Multi-head attention + positional encodings | ⬜ |
| **M3** | The full GPT: transformer blocks, LayerNorm, MLP, embeddings | ⬜ |
| **M4** | Tokenizer + TinyStories data pipeline | ⬜ |
| **M5** | Training loop: train the model, plot loss curves, save checkpoints | ⬜ |
| **M6** | Text generation + KV-caching for fast inference + sample gallery | ⬜ |

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m pytest        # run the tests
```

---

# Part 1 — What is attention, really?

A language model reads a sequence of **tokens** (think: words or word-pieces) and tries to
predict the next one. To predict well, each position in the sequence needs to gather
information from earlier positions. In the sentence *"The cat sat on the ___"*, the word
that goes in the blank depends on *cat* and *sat* far more than on *the*.

**Attention is a lookup mechanism that lets every position ask: "which earlier positions
are relevant to me, and what information should I take from them?"**

## Queries, keys, and values

Each token arrives as a **vector** (a list of numbers) of size `d_model` — its
*embedding*. From that one vector we compute three different vectors, using three learned
weight matrices:

- **Query (Q)** — "what am I looking for?"
- **Key (K)** — "what do I contain, for others searching?"
- **Value (V)** — "what information do I actually hand over if someone attends to me?"

A useful analogy: a library. Your **query** is the topic you're researching. Each book has
a **key** (its title/index card) that you match your query against. Once you decide which
books matter, what you actually read is their contents — the **value**.

Why three separate matrices instead of comparing embeddings directly? Because "what I'm
looking for" and "what I advertise to others" are different roles. The word *sat* might
*search* for its subject (who sat?) while *advertising* itself as an action. Learned Q/K/V
projections let one token play different roles in different comparisons.

## The formula

For a sequence of `T` tokens stacked into matrices `Q`, `K`, `V` (each row = one token):

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

Reading it inside-out:

1. **`Q·Kᵀ`** — every query dotted with every key. The dot product of two vectors is large
   when they point in similar directions, so this produces a `T×T` table of raw
   "relevance scores": entry `(i, j)` says how much token `i`'s query matches token `j`'s
   key.

2. **`/ √d_k`** — the scaling. `d_k` is the length of each key vector. Dot products of
   long random vectors have a spread (standard deviation) that grows like `√d_k`, so
   without this division the scores get huge as vectors get longer. Huge scores push
   softmax into a regime where it outputs almost-pure 0s and 1s, and its gradients vanish
   — the model stops learning. Dividing by `√d_k` keeps scores in a healthy range.
   (The tests verify this: scaled scores keep variance ≈ 1 regardless of `d_k`.)

3. **`softmax(...)`** — turns each row of scores into a probability distribution:
   all positive, summing to 1. Row `i` now says "token `i` spends 60% of its attention on
   token 2, 30% on token 5, ..." These are the **attention weights**.

4. **`... · V`** — each token's output is the weighted average of all the value vectors,
   using its attention weights. If token `i` attends 90% to token `j`, its output is
   mostly token `j`'s value vector.

So the output for each token is a *blend of information from the tokens it found
relevant*. That blend is what gets passed to the next layer.

## Causal masking — no peeking at the future

We're building a GPT, which is trained to predict the **next** token. If position 3 could
attend to position 7 during training, it could just copy the answer — the model would
ace training and be useless at generation time, when the future doesn't exist yet.

The fix: before the softmax, overwrite every score where `j > i` (a key that lies in the
future of the query) with `-infinity`. Softmax of `-inf` is exactly 0, so future tokens
get zero attention weight and contribute nothing. The allowed region forms a lower
triangle of the `T×T` score table, which is why you'll see `torch.tril` (**tri**angle,
**l**ower) in the code.

## The code

Implemented in [src/attention.py](src/attention.py):

- `scaled_dot_product_attention(q, k, v, mask)` — the four steps above, ~10 lines.
- `SelfAttentionHead` — an `nn.Module` that owns the learned Q/K/V projection matrices,
  applies them to the input, builds the causal mask, and calls the function above.

Tested in [tests/test_attention.py](tests/test_attention.py), including the two
properties that matter most:

- **Rows of attention weights sum to 1** (they're probability distributions).
- **Causality**: changing a *later* token must not change any *earlier* token's output.
  The test edits token 5 and asserts outputs 0–4 are bit-for-bit identical.

---

*Parts 2–6 will be written as their milestones are built.*
