---
layout: chapter
title: "Attention"
chapter: 5
permalink: /attention/
description: >
  Queries, keys and values: how every token reads every other token in one step, worked by hand.
---


### Two things already on the table

From **[Sequence Models]({{ '/sequence-models/' | relative_url }})**: an RNN passes information along one step at a time. Token 50 hears about token 1 only after 49 handoffs. It is also slow, because step *t* must wait for step *t-1*.

From **[Tokenization]({{ '/tokenization/' | relative_url }})**: text has become integer IDs, and each ID has become an embedding vector. Those vectors are what attention works on.

Attention is the fix for the sequence-model wall, applied to the [Tokenization]({{ '/tokenization/' | relative_url }}) vectors.

### The idea

> Every token looks at every other token directly, and decides how much each one matters.

Think of a lookup in a library.

* **Query:** the question on your sticky note.
* **Key:** the label on each book's cover.
* **Value:** what is inside each book.

You compare your note with every cover and score the matches. Then you read a blend of all the books, weighted by those scores.

If you think in code: a dictionary returns one value for an exact key match. Attention is a *soft* dictionary. It returns a weighted average of all values, weighted by how close the query is to each key.

<div class="fig"><svg viewBox="0 0 720 290" role="img" aria-label="RNN passes information one hop at a time; attention reads every token directly"><defs><marker id="f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><text x="20" y="24" class="d-h">RNN: information moves one hop at a time</text><rect x="40" y="40" width="100" height="40" rx="8" class="d-hi"/><text x="90" y="65" text-anchor="middle" class="d-t">The</text><line x1="142" y1="60" x2="166" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="170" y="40" width="100" height="40" rx="8" class="d-box"/><text x="220" y="65" text-anchor="middle" class="d-t">cat</text><line x1="272" y1="60" x2="296" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="300" y="40" width="100" height="40" rx="8" class="d-box"/><text x="350" y="65" text-anchor="middle" class="d-t">sat</text><line x1="402" y1="60" x2="426" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="430" y="40" width="100" height="40" rx="8" class="d-box"/><text x="480" y="65" text-anchor="middle" class="d-t">on</text><line x1="532" y1="60" x2="556" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="560" y="40" width="100" height="40" rx="8" class="d-hi"/><text x="610" y="65" text-anchor="middle" class="d-t">mat</text><text x="360" y="108" text-anchor="middle" class="d-ts">"The" reaches "mat" after 4 sequential hops, each waiting for the last</text><text x="20" y="140" class="d-h">Attention: every token reads every other token directly</text><rect x="40" y="200" width="100" height="40" rx="8" class="d-box"/><text x="90" y="225" text-anchor="middle" class="d-t">The</text><rect x="170" y="200" width="100" height="40" rx="8" class="d-box"/><text x="220" y="225" text-anchor="middle" class="d-t">cat</text><rect x="300" y="200" width="100" height="40" rx="8" class="d-box"/><text x="350" y="225" text-anchor="middle" class="d-t">sat</text><rect x="430" y="200" width="100" height="40" rx="8" class="d-box"/><text x="480" y="225" text-anchor="middle" class="d-t">on</text><rect x="560" y="200" width="100" height="40" rx="8" class="d-hi"/><text x="610" y="225" text-anchor="middle" class="d-t">mat</text><path d="M90 200 Q335 102 580 197" class="d-att" marker-end="url(#f1a)"/><path d="M220 200 Q410 124 600 197" class="d-att" marker-end="url(#f1a)"/><path d="M350 200 Q485 146 620 197" class="d-att" marker-end="url(#f1a)"/><path d="M480 200 Q560 168 640 197" class="d-att" marker-end="url(#f1a)"/><text x="360" y="272" text-anchor="middle" class="d-ts">"mat" reads all four tokens in a single step, and all tokens do this at the same time</text></svg><div class="figcap">Path length. An RNN needs up to n hops between two tokens. Attention needs one.</div></div>

Two consequences follow from the picture:

* **Short paths.** Any token reaches any other in one step, so long-range links no longer fade.
* **Parallel.** No token waits for another, so a GPU computes all positions at once. This is what made scale possible.

### How it works, step by step

Start with **X**: *n* tokens, each an embedding of *d* numbers.

1. **Project.** Build three versions of X using three learned matrices: **Q = X·W_Q**, **K = X·W_K**, **V = X·W_V**. Same input, three roles.
2. **Score.** Compute **S = Q·K<sup>T</sup>**. This is an *n×n* grid. Entry (*i*, *j*) says how well token *i*'s query matches token *j*'s key.
3. **Scale.** Divide by **√d_k**, where *d_k* is the length of a key vector.
4. **Softmax.** Apply it to each row. Scores become weights between 0 and 1 that sum to 1.
5. **Mix.** Multiply the weights by **V**. Each token's new vector is a weighted blend of all the value vectors.

<div class="fig"><svg viewBox="0 0 780 340" role="img" aria-label="Attention pipeline from embeddings X to output"><defs><marker id="f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="15" y="140" width="105" height="60" rx="8" class="d-box"/><text x="67.5" y="167.0" text-anchor="middle" class="d-t">X</text><text x="67.5" y="184.0" text-anchor="middle" class="d-ts">embeddings n×d</text><rect x="185" y="30" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="55.0" text-anchor="middle" class="d-t">Q = X·W_Q</text><text x="242.5" y="72.0" text-anchor="middle" class="d-ts">what I look for</text><rect x="185" y="142" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="167.0" text-anchor="middle" class="d-t">K = X·W_K</text><text x="242.5" y="184.0" text-anchor="middle" class="d-ts">what I offer</text><rect x="185" y="254" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="279.0" text-anchor="middle" class="d-t">V = X·W_V</text><text x="242.5" y="296.0" text-anchor="middle" class="d-ts">what I carry</text><line x1="121" y1="160" x2="183" y2="70" class="d-line" marker-end="url(#f2a)"/><line x1="121" y1="170" x2="183" y2="170" class="d-line" marker-end="url(#f2a)"/><line x1="121" y1="180" x2="183" y2="282" class="d-line" marker-end="url(#f2a)"/><rect x="365" y="80" width="120" height="64" rx="8" class="d-box"/><text x="425.0" y="109.0" text-anchor="middle" class="d-t">Q·K<tspan dy="-6" font-size="10">T</tspan></text><text x="425.0" y="126.0" text-anchor="middle" class="d-ts">scores n×n</text><line x1="301" y1="62" x2="363" y2="100" class="d-line" marker-end="url(#f2a)"/><line x1="301" y1="170" x2="363" y2="124" class="d-line" marker-end="url(#f2a)"/><rect x="540" y="80" width="120" height="64" rx="8" class="d-hi"/><text x="600.0" y="109.0" text-anchor="middle" class="d-t">÷√d_k, softmax</text><text x="600.0" y="126.0" text-anchor="middle" class="d-ts">weights n×n</text><line x1="486" y1="112" x2="538" y2="112" class="d-line" marker-end="url(#f2a)"/><rect x="600" y="210" width="150" height="64" rx="8" class="d-box"/><text x="675.0" y="239.0" text-anchor="middle" class="d-t">weights · V</text><text x="675.0" y="256.0" text-anchor="middle" class="d-ts">output n×d</text><line x1="630" y1="145" x2="660" y2="208" class="d-line" marker-end="url(#f2a)"/><line x1="301" y1="282" x2="598" y2="250" class="d-line" marker-end="url(#f2a)"/><text x="20" y="325" class="d-ts">Same input X, three learned projections. Scores say who matters; V says what gets passed along.</text></svg><div class="figcap">The whole mechanism in one picture: Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V</div></div>

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
```

**What comes out.** The output has the same shape as the input: *n* vectors of *d* numbers. But each vector is now *context-aware*. The vector for "bank" differs depending on whether "river" or "money" sits nearby.

**Why divide by √d_k?** A dot product of two random vectors with *d* components has variance that grows with *d*. Large scores push softmax towards one-hot, where the gradient almost vanishes. Dividing by √d_k keeps the scores in a range where softmax has not collapsed to one-hot and gradients still flow.

### A worked example

Three tokens, vectors of length 2. These numbers are hand-picked toys. In a real model they come from learned matrices.

| Token | Q (what it looks for) | K (what it offers) | V (what it carries) |
|---|---|---|---|
| The | [1, 0] | [1, 0] | [1, 0] |
| cat | [0, 1] | [0, 2] | [0, 3] |
| sat | [1, 2] | [1, 1] | [2, 1] |

**Step 2: scores, Q·K<sup>T</sup>.** Rows are queries, columns are keys.

| | The | cat | sat |
|---|---|---|---|
| **The** | 1 | 0 | 1 |
| **cat** | 0 | 2 | 1 |
| **sat** | 1 | 4 | 3 |

**Steps 3-4: scale, then softmax.** Divide by √2 ≈ 1.41, then softmax each row.

<div class="fig"><svg viewBox="0 0 460 300" role="img" aria-label="Attention weights heatmap for the worked example"><text x="280.0" y="22" text-anchor="middle" class="d-h">Key: the token being looked at</text><text x="180.0" y="48" text-anchor="middle" class="d-t">The</text><text x="280.0" y="48" text-anchor="middle" class="d-t">cat</text><text x="380.0" y="48" text-anchor="middle" class="d-t">sat</text><text x="14" y="156.0" class="d-h" transform="rotate(-90 14 156.0)" text-anchor="middle">Query: the token asking</text><text x="118" y="97.0" text-anchor="end" class="d-t">The</text><rect x="130" y="60" width="100" height="64" class="d-cell"/><rect x="130" y="60" width="100" height="64" class="d-fill" fill-opacity="0.36"/><text x="180.0" y="97.0" text-anchor="middle" class="d-t">0.40</text><rect x="230" y="60" width="100" height="64" class="d-cell"/><rect x="230" y="60" width="100" height="64" class="d-fill" fill-opacity="0.18"/><text x="280.0" y="97.0" text-anchor="middle" class="d-t">0.20</text><rect x="330" y="60" width="100" height="64" class="d-cell"/><rect x="330" y="60" width="100" height="64" class="d-fill" fill-opacity="0.36"/><text x="380.0" y="97.0" text-anchor="middle" class="d-t">0.40</text><text x="118" y="161.0" text-anchor="end" class="d-t">cat</text><rect x="130" y="124" width="100" height="64" class="d-cell"/><rect x="130" y="124" width="100" height="64" class="d-fill" fill-opacity="0.13"/><text x="180.0" y="161.0" text-anchor="middle" class="d-t">0.14</text><rect x="230" y="124" width="100" height="64" class="d-cell"/><rect x="230" y="124" width="100" height="64" class="d-fill" fill-opacity="0.52"/><text x="280.0" y="161.0" text-anchor="middle" class="d-t">0.58</text><rect x="330" y="124" width="100" height="64" class="d-cell"/><rect x="330" y="124" width="100" height="64" class="d-fill" fill-opacity="0.25"/><text x="380.0" y="161.0" text-anchor="middle" class="d-t">0.28</text><text x="118" y="225.0" text-anchor="end" class="d-t">sat</text><rect x="130" y="188" width="100" height="64" class="d-cell"/><rect x="130" y="188" width="100" height="64" class="d-fill" fill-opacity="0.06"/><text x="180.0" y="225.0" text-anchor="middle" class="d-t">0.07</text><rect x="230" y="188" width="100" height="64" class="d-cell"/><rect x="230" y="188" width="100" height="64" class="d-fill" fill-opacity="0.56"/><text x="280.0" y="225.0" text-anchor="middle" class="d-t">0.62</text><rect x="330" y="188" width="100" height="64" class="d-cell"/><rect x="330" y="188" width="100" height="64" class="d-fill" fill-opacity="0.28"/><text x="380.0" y="225.0" text-anchor="middle" class="d-t">0.31</text><text x="280.0" y="282" text-anchor="middle" class="d-ts">Each row sums to 1. Darker means more attention.</text></svg><div class="figcap">Attention weights from the worked example. Read each row as one token's reading list.</div></div>

Read the last row. "sat" puts 62% of its attention on "cat". The verb found its subject.

**Step 5: mix the values.** For "sat":

```
0.07·[1, 0]  +  0.62·[0, 3]  +  0.31·[2, 1]  =  [0.69, 2.17]
```

All three outputs:

| Token | New vector |
|---|---|
| The | [1.20, 0.99] |
| cat | [0.71, 2.01] |
| sat | [0.69, 2.17] |

"sat" started as the value [2, 1]. It now carries a lot of "cat" in it: the vector is context-aware.

### Self, cross and causal attention

The mechanism is fixed. What changes is where Q, K and V come from.

| Variant | Q comes from | K and V come from | Used in |
|---|---|---|---|
| **Self-attention** | The sequence | The same sequence | Encoders, every layer of an LLM |
| **Cross-attention** | One sequence (e.g. decoder) | Another (e.g. encoder output) | Translation, text-conditioned image generation |
| **Causal self-attention** | The sequence | The same sequence, with the future hidden | GPT-style text generation |

**Causal masking.** When generating text, a token must not read tokens that have not been written yet. Before softmax, scores for future positions are set to −∞. Softmax turns those into weight 0.

| Query ↓ / Key → | The | cat | sat | down |
|---|---|---|---|---|
| **The** | ✓ | ✗ | ✗ | ✗ |
| **cat** | ✓ | ✓ | ✗ | ✗ |
| **sat** | ✓ | ✓ | ✓ | ✗ |
| **down** | ✓ | ✓ | ✓ | ✓ |

### Limits to know

* **Order-blind.** Attention treats its input as a bag of vectors. Shuffle the tokens and you get the same outputs, shuffled. Order must be injected separately (positional encoding, in the [Transformer]({{ '/transformer/' | relative_url }})).
* **Quadratic cost.** The score grid is *n×n*. Double the context length and the grid grows 4×. A 1,000-token input means a million scores per head per layer. A 100,000-token input means ten billion. Implementations such as [FlashAttention]({{ '/extras/flashattention/' | relative_url }}) avoid storing the grid, but the compute still grows quadratically.
* **Weights are not explanations.** A high weight shows where information flowed. It does not prove why the model made a decision.

### The mechanism in real code

The pieces above are not a toy. Two companion sources implement exactly this. The excerpts are cut verbatim - elisions marked `...` - with links to the exact lines.

**The embedding lookup**, from [`chargpt.mojo`, `CharGPT.__call__`, lines 550-561](https://github.com/ratulb/chargpt/blob/main/chargpt.mojo#L550-L561). It is the [Tokenization]({{ '/tokenization/' | relative_url }}) lookup, plus a learned vector per position:

```mojo
# Look up token and absolute position embeddings, then add (broadcasts).
var token_embeddings = self.token_embedding_table(
    indices.to_dtype[INT64]()
)  # (B, T, n_embd)
var position_embeddings = self.position_embedding_table(
    Tensor[INT64].arange(Int64(token_count))
)  # (T, n_embd) broadcasts to (B, T, n_embd)
var x = token_embeddings + position_embeddings
```

**The forward pass, multi-head and causal**, from [`chargpt.mojo`, `MultiHeadAttention.__call__`, lines 227-267](https://github.com/ratulb/chargpt/blob/main/chargpt.mojo#L227-L267). Read it against the five steps above:

```mojo
# Fused QKV projection, then split along feature axis.
var qkv = self.c_attn(x)  # (B, T, 3*C)
var q = qkv.slice(0, C, axis=2)  # (B, T, C)
...
# (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
q = q.reshape(B, T, self.n_head, self.head_dim).permute([0, 2, 1, 3])
...
var scaled_attn_scores = (
    q.matmul(k) * self.inv_scale
)  # (B, n_head, T, T)
# The mask goes in before softmax: every "future" cell (j > i) is set
...
var masked_scores = scaled_attn_scores.masked_fill(
    self.tril[:T, :T] == 0, neg_inf[F32]()
)
var attn_weights = masked_scores.softmax(axes=[-1])
...
var weighted_values = attenuated_attn.matmul(
    v
)  # (B, n_head, T, head_dim)
...
return self.c_proj(values)
```

Every line maps onto the steps: `c_attn` builds Q, K and V (step 1); `q.matmul(k)` is the score grid (step 2); `inv_scale` is the 1/√d_k (step 3); the mask hides the future and softmax turns each row into weights (step 4); `matmul(v)` is the weighted mix (step 5). `c_proj` is the piece the [Transformer]({{ '/transformer/' | relative_url }}) adds: one more linear layer that mixes the heads back together.

**The reusable version.** tenmo ships the same attention as a library layer, with a runtime `causal` flag that switches between GPT-style causal and [BERT]({{ '/extras/bert/' | relative_url }})-style bidirectional attention: [`tenmo/attention.mojo`, `SelfAttention._forward`](https://github.com/ratulb/tenmo/blob/main/tenmo/attention.mojo#L218). Same math - fused QKV, reshape into heads, masked softmax, concatenate, output projection - written for reuse rather than for reading.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [RNN and LSTM]({{ '/sequence-models/' | relative_url }}) | Attention removes the sequential bottleneck by giving every token a direct path to every other |
| ← | [Tokenization]({{ '/tokenization/' | relative_url }}) | Tokens become IDs, then embeddings. Attention operates on those vectors, so the choice of tokenizer sets the units attention works with |
| → | [The Transformer]({{ '/transformer/' | relative_url }}) | One attention layer plus a feed-forward layer, wrapped in residual connections and normalization, is a block. Multi-head means several attention computations in parallel. Positional encoding fixes the order-blindness |
| → | [Diffusion]({{ '/diffusion/' | relative_url }}) | Attention appears inside diffusion models too. Cross-attention is how a text prompt steers image generation |
| → | [Agents]({{ '/agents/' | relative_url }}) | The context window is the agent's working memory. Quadratic cost is why it is limited, and why long-term memory and retrieval exist |
| → | [Ops]({{ '/ops-landscape/' | relative_url }}) | Context length drives latency and cost, which is what LLMOps spends its time managing |

</details>

### Try it, then check yourself

Reproduce the worked example:

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

Q = np.array([[1, 0], [0, 1], [1, 2]], dtype=float)  # The, cat, sat
K = np.array([[1, 0], [0, 2], [1, 1]], dtype=float)
V = np.array([[1, 0], [0, 3], [2, 1]], dtype=float)

scores  = Q @ K.T
weights = softmax(scores / np.sqrt(K.shape[1]))
output  = weights @ V

print(weights.round(2))
print(output.round(2))
```

Then answer these without looking back:

* What would change if you removed the √d_k, and why does it matter for large *d*?
* Change K for "cat" so that "sat" attends mostly to "The". Predict the new weights, then run it.
* Why does text generation need a causal mask, while a classifier that reads a whole sentence does not?
* Shuffle the input tokens. What happens to the output without positional encoding?
* Why does doubling the context length quadruple the score grid?

