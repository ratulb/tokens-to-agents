---
layout: chapter
title: "Tokenization"
chapter: 3
permalink: /tokenization/
description: >
  From text to token IDs: the pipeline, BPE training, vocabulary trade-offs, embeddings and quirks.
---


### Text is not numbers

Neural networks do arithmetic. Text is not numbers. Something has to turn one into the other, and that something is the **tokenizer**.

It sits in front of everything else, and it quietly sets numbers that later topics depend on:

* How many tokens a text becomes: this is *n* in [Attention]({{ '/attention/' | relative_url }}). Attention cost grows with *n*².
* How many distinct tokens exist: this is *V* in the [Transformer]({{ '/transformer/' | relative_url }}). It sets the size of the embedding table and the output layer.
* What each request costs in [Ops]({{ '/ops-landscape/' | relative_url }}), because providers meter tokens.

The unit also mattered in [Sequence Models]({{ '/sequence-models/' | relative_url }}). A sequential RNN pays for every extra step, so shorter sequences were always worth chasing.

### The pipeline

Four stages produce IDs. A fifth, the embedding lookup, turns IDs into vectors.

<div class="fig"><svg viewBox="0 0 800 200" role="img" aria-label="Tokenization pipeline from raw text to embeddings"><defs><marker id="f31a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="70" width="110" height="54" rx="8" class="d-box"/><text x="65.0" y="94.0" text-anchor="middle" class="d-t">Raw text</text><text x="65.0" y="111.0" text-anchor="middle" class="d-ts">what you type</text><text x="65.0" y="148" text-anchor="middle" class="d-ex">unbelievable!</text><line x1="122" y1="97" x2="141" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="144" y="70" width="110" height="54" rx="8" class="d-box"/><text x="199.0" y="94.0" text-anchor="middle" class="d-t">Normalize</text><text x="199.0" y="111.0" text-anchor="middle" class="d-ts">often a no-op</text><text x="199.0" y="148" text-anchor="middle" class="d-ex">unbelievable!</text><line x1="256" y1="97" x2="275" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="278" y="70" width="110" height="54" rx="8" class="d-box"/><text x="333.0" y="94.0" text-anchor="middle" class="d-t">Pre-tokenize</text><text x="333.0" y="111.0" text-anchor="middle" class="d-ts">split into chunks</text><text x="333.0" y="148" text-anchor="middle" class="d-ex">unbelievable | !</text><line x1="390" y1="97" x2="409" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="412" y="70" width="110" height="54" rx="8" class="d-hi"/><text x="467.0" y="94.0" text-anchor="middle" class="d-t">Subword split</text><text x="467.0" y="111.0" text-anchor="middle" class="d-ts">apply the merges</text><text x="467.0" y="148" text-anchor="middle" class="d-ex">un|believ|able|!</text><line x1="524" y1="97" x2="543" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="546" y="70" width="110" height="54" rx="8" class="d-box"/><text x="601.0" y="94.0" text-anchor="middle" class="d-t">Token IDs</text><text x="601.0" y="111.0" text-anchor="middle" class="d-ts">vocabulary lookup</text><text x="601.0" y="148" text-anchor="middle" class="d-ex">412 9087 633 7</text><line x1="658" y1="97" x2="677" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="680" y="70" width="110" height="54" rx="8" class="d-box"/><text x="735.0" y="94.0" text-anchor="middle" class="d-t">Embeddings</text><text x="735.0" y="111.0" text-anchor="middle" class="d-ts">rows of table E</text><text x="735.0" y="148" text-anchor="middle" class="d-ex">4 × d matrix</text><path d="M10 58 V50 H522 V58" class="d-axis" fill="none"/><text x="266.0" y="40" text-anchor="middle" class="d-h">Tokenizer: built by counting, then frozen</text><path d="M546 58 V50 H790 V58" class="d-axis" fill="none"/><text x="668.0" y="40" text-anchor="middle" class="d-h">Model: learned</text><text x="10" y="186" text-anchor="start" class="d-ts">Example text and IDs are illustrative. Real IDs depend on the tokenizer.</text></svg><div class="figcap">The path from text to vectors. The first four stages are fixed before the model is trained.</div></div>

The tokenizer is **not neural**. It is built by counting, once, before the model exists. Then it is frozen. The model is trained afterwards, on text already converted to IDs by that tokenizer.

### Choosing the unit

| Unit | Pro | Con |
|---|---|---|
| **Word** | Simple, short sequences | Huge vocabulary. Unseen words become an unknown token |
| **Character** | Tiny vocabulary, no unknowns | Very long sequences |
| **Subword** (BPE, WordPiece) | Common words stay whole, rare words split into known pieces | Needs a trained vocabulary. Splits can look odd |
| **Byte** | 256 symbols cover any text in any language. Nothing is ever unknown | Long sequences — one token per byte, several per non-ASCII character — unless frequent byte pairs are merged into single tokens (BPE) |

Modern LLMs mostly use **byte-level BPE**: subword merges, with bytes as the starting alphabet.

### How a tokenizer is trained

Training a tokenizer is a series of design decisions, then one counting algorithm.

| Decision | What it controls | Typical choice |
|---|---|---|
| **Training corpus** | Which languages, code and jargon get efficient tokens | A sample of the model's own training data |
| **Normalization** | Unicode form: which code points spell a character — é as one code point (NFC) vs e + combining accent (NFD), visually identical but different bytes; also case and whitespace | Light cleanup. Modern LLMs rarely lowercase |
| **Pre-tokenization** | Boundaries that merges may not cross | A regex that separates words, numbers and punctuation |
| **Base alphabet** | The smallest symbols. Anything outside it would be unknown | 256 bytes |
| **Algorithm** | How new pieces are chosen | BPE is the most common |
| **Vocabulary size *V*** | When to stop | Tens of thousands up to 100,000+ |
| **Special tokens** | Control symbols reserved up front | End-of-text, padding, chat markers |

The corpus decision matters most. **A tokenizer is a statistical summary of the text it was trained on.** Whatever was common gets single tokens. Whatever was rare gets split into many small pieces.

### BPE training, step by step

Byte-pair encoding began as a data-compression trick: replace the most common pair of symbols with a new symbol. A tokenizer applies the same idea to text.

1. **Count words** in the corpus. (Counting unique words and their frequencies avoids rescanning raw text.)
2. **Start** with each word split into base symbols: characters or bytes.
3. **Count every adjacent pair** of symbols, weighted by word frequency.
4. **Merge the most frequent pair** into one new symbol. Add it to the vocabulary and record the merge.
5. **Repeat** from step 3 until the vocabulary reaches the target size *V*.

The output is two things: a **vocabulary** and an **ordered list of merges**. There is no gradient and no neural network. It is counting.

**Why split into words first.** Merging is only allowed inside a pre-tokenized chunk. Without that boundary, BPE on raw text would learn cross-word pairs - `e` followed by a space, space followed by `c` - and produce tokens like `"the cat"`. That breaks the compositional point of subwords: if `"the cat"` is one token, nothing learned about `"the"` or `"cat"` alone transfers, and the same word gets different IDs depending on what follows it. The pre-tokenizer (the pipeline above) draws the boundaries; BPE fills in subword structure inside each one. Which symbols count as neighbours for merging is decided in that earlier step, not by BPE itself.

<div class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="How the word newest is built up by successive BPE merges"><text x="10" y="22" text-anchor="start" class="d-h">The word "newest" as the merges are learned (merges 3-4, for "low", change nothing here)</text><text x="10" y="63" text-anchor="start" class="d-t">start: characters</text><rect x="290" y="40" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="62.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="40" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="62.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="40" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="62.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="40" width="36" height="34" rx="8" class="d-box"/><text x="431.0" y="62.0" text-anchor="middle" class="d-t">e</text><rect x="454" y="40" width="36" height="34" rx="8" class="d-box"/><text x="472.0" y="62.0" text-anchor="middle" class="d-t">s</text><rect x="495" y="40" width="36" height="34" rx="8" class="d-box"/><text x="513.0" y="62.0" text-anchor="middle" class="d-t">t</text><text x="10" y="109" text-anchor="start" class="d-t">merge 1:  e + s → es</text><rect x="290" y="86" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="108.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="86" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="108.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="86" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="108.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="86" width="60" height="34" rx="8" class="d-hi"/><text x="443.0" y="108.0" text-anchor="middle" class="d-t">es</text><rect x="478" y="86" width="36" height="34" rx="8" class="d-box"/><text x="496.0" y="108.0" text-anchor="middle" class="d-t">t</text><text x="10" y="155" text-anchor="start" class="d-t">merge 2:  es + t → est</text><rect x="290" y="132" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="154.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="132" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="154.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="132" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="154.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="132" width="84" height="34" rx="8" class="d-hi"/><text x="455.0" y="154.0" text-anchor="middle" class="d-t">est</text><line x1="10" y1="172" x2="750" y2="172" class="d-dash"/><text x="750" y="188" text-anchor="end" class="d-ts">a budget of 4 merges in total stops here: newest = n|e|w|est</text><text x="10" y="201" text-anchor="start" class="d-t">merge 5 (beyond that budget):  e + w → ew</text><rect x="290" y="178" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="200.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="178" width="60" height="34" rx="8" class="d-hi"/><text x="361.0" y="200.0" text-anchor="middle" class="d-t">ew</text><rect x="396" y="178" width="84" height="34" rx="8" class="d-box"/><text x="438.0" y="200.0" text-anchor="middle" class="d-t">est</text><text x="10" y="247" text-anchor="start" class="d-t">merge 6:  ew + est → ewest</text><rect x="290" y="224" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="246.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="224" width="132" height="34" rx="8" class="d-hi"/><text x="397.0" y="246.0" text-anchor="middle" class="d-t">ewest</text><text x="10" y="293" text-anchor="start" class="d-t">merge 7:  n + ewest → newest</text><rect x="290" y="270" width="156" height="34" rx="8" class="d-hi"/><text x="368.0" y="292.0" text-anchor="middle" class="d-t">newest</text></svg><div class="figcap">BPE builds big tokens out of small ones, one merge at a time. The highlighted token is the one just created.</div></div>

**Worked example.** A toy corpus of four words, with counts:

| Word | Count | Starting symbols |
|---|---|---|
| low | 5 | l o w |
| lower | 2 | l o w e r |
| newest | 6 | n e w e s t |
| widest | 3 | w i d e s t |

There are 10 base symbols: d, e, i, l, n, o, r, s, t, w. Now run the loop. When two pairs tie, take the alphabetically first - a toy convention. Real implementations use their own deterministic rule (tiktoken keeps the pair inserted first), and what matters is that the rule is fixed: it decides the IDs, and IDs are baked into model weights.

| Merge | Pair | Count | New token | Why |
|---|---|---|---|---|
| 1 | e + s | 9 | `es` | In "newest" (6) and "widest" (3) |
| 2 | es + t | 9 | `est` | Same words |
| 3 | l + o | 7 | `lo` | In "low" (5) and "lower" (2) |
| 4 | lo + w | 7 | `low` | Same words |
| 5 | e + w | 6 | `ew` | In "newest" |
| 6 | ew + est | 6 | `ewest` | In "newest" |
| 7 | n + ewest | 6 | `newest` | The whole word |

Merges 1 and 2 are the useful ones. "est" is a real suffix, and it was learned from nothing but counts.

**The stopping rule is the vocabulary size.** Suppose the budget is 10 base symbols plus 4 merges, so *V* = 14. Stop after merge 4. The vocabulary is:

```
d e i l n o r s t w   es est lo low
```

IDs are handed out in that order: base symbols first (0-9), then merges (10-13). GPT-2 does the same. Its 50,257 tokens are 256 bytes, plus 50,000 merges, plus 1 end-of-text token.

**Using the trained tokenizer.** To encode a word, split it into base symbols, then apply the merges **in the order they were learned**. The merge list is a priority list. A trained tokenizer is applied, never retrained.

| Word | Pieces with *V* = 14 |
|---|---|
| low | `low` |
| lower | `low` `e` `r` |
| newest | `n` `e` `w` `est` |
| widest | `w` `i` `d` `est` |
| **lowest** (never seen in training) | `low` `est` |
| **newer** (never seen in training) | `n` `e` `w` `e` `r` |

Two lessons. An unseen word is not a failure: "lowest" decomposes into pieces the tokenizer already knows. And "newer" shows the cost of a small vocabulary: with only 4 merges, it falls back to nearly single characters.

### Other training recipes

BPE is not the only way to choose pieces.

| Method | Direction | How pieces are chosen | Seen in |
|---|---|---|---|
| **BPE** | Bottom-up | Merge the most frequent pair | GPT-2 onwards, Llama 3 (byte-level) |
| **WordPiece** | Bottom-up | Merge the pair with the best score: count(ab) / (count(a) × count(b)). It favors pairs whose parts rarely appear apart | [BERT]({{ '/extras/bert/' | relative_url }}). Continuation pieces are marked with `##` |

**Why the WordPiece score is not just frequency.** Suppose `qu` occurs 80 times, `q` 82 times and `u` 90 times: score = 80 / (82 × 90) = 0.011. Suppose `th` occurs more often, 100 times, but `t` and `h` are everywhere (`t` = 1,100, `h` = 900): score = 100 / (1,100 × 900) = 0.00010. BPE merges `th` first, because 100 > 80. WordPiece merges `qu` first: `q` is followed by `u` 80 of its 82 times, so the parts rarely appear apart, while `t` is followed by `h` only 100 of its 1,100 times. High co-occurrence is not enough — each part must also rarely show up without the other.

**SentencePiece** is a library that trains BPE directly on raw text. It treats whitespace as an ordinary symbol, so it needs no language-specific pre-tokenization.

### Vocabulary size: the trade-off

*V* is a dial. Both ends cost something.

| | Small *V* | Large *V* |
|---|---|---|
| Tokens per text (*n*) | More. Attention cost grows as *n*² ([Attention]({{ '/attention/' | relative_url }})) | Fewer. More text fits in the context window |
| Embedding and output tables ([Transformer]({{ '/transformer/' | relative_url }})) | Small | Large: *V* rows of *d* numbers each |
| Rare tokens | Few | Many, each seen only a handful of times in training, so poorly learned |

For English text, GPT-style tokenizers produce very roughly one token per 0.75 words. Languages and scripts that were thin in the tokenizer's corpus need many more tokens for the same meaning. That means higher cost and less usable context for those users.

<div class="fig"><svg viewBox="0 0 760 190" role="img" aria-label="Embedding table parameters for three vocabulary sizes"><text x="10" y="22" text-anchor="start" class="d-h">Embedding table size at d = 768 (number of parameters)</text><text x="180" y="64" text-anchor="end" class="d-t">32,000</text><rect x="190" y="44" width="117.3" height="28" rx="5" class="d-bar"/><text x="315.2654690618763" y="64" text-anchor="start" class="d-t">24.6M</text><text x="180" y="108" text-anchor="end" class="d-t">50,257 (GPT-2)</text><rect x="190" y="88" width="184.2" height="28" rx="5" class="d-bar"/><text x="382.16908370758483" y="108" text-anchor="start" class="d-t">38.6M</text><text x="180" y="152" text-anchor="end" class="d-t">128,256 (Llama 3)</text><rect x="190" y="132" width="470.0" height="28" rx="5" class="d-bar"/><text x="668.0" y="152" text-anchor="start" class="d-t">98.5M</text><text x="10" y="178" text-anchor="start" class="d-ts">Vocabulary size is linear in cost: the table has V rows of d numbers.</text></svg><div class="figcap">What a bigger vocabulary costs in the embedding table alone. The output layer costs the same again unless the two are shared.</div></div>

### From IDs to vectors

After the tokenizer's work is done, the model sees only integers. The first layer is a lookup table **E** with *V* rows and *d* columns. Token ID *t* selects row *t*.

Continuing the toy example, "lowest" becomes `low` `est`, which are IDs 13 and 11. With *d* = 3:

```
ID 13 (low)  ->  E[13] = [ 0.31, -0.52, 0.08]
ID 11 (est)  ->  E[11] = [-0.17,  0.44, 0.90]
```

Stack the rows and you have **X**, a 2×3 matrix. This is exactly the input that [Attention]({{ '/attention/' | relative_url }}) starts from. (These values are made up. In a real model they are learned during training.)

Notice the division of labor. The **tokenizer** is statistics, and it is fixed. The **embeddings** are learned, and they keep changing until training ends. You cannot swap in a different tokenizer later: every row of **E** was learned for a specific token.

**Special tokens.** The vocabulary also holds control symbols that never come from ordinary text:

* **End-of-text** (GPT-2 calls it `<|endoftext|>`): marks where one document ends and the next begins.
* **Begin / end of sequence:** frame a single input or output.
* **Padding:** fills a batch to equal length. The model is told to ignore it.
* **Chat and tool markers:** role labels and tool-call delimiters are built from reserved tokens plus a template. Agent frameworks depend on that exact formatting.

### Quirks you will meet

Most strange behavior around text traces back to the tokenizer.

* **Spaces are part of tokens.** `" cat"` (with a leading space) and `"cat"` are different tokens with different IDs. A stray trailing space in a prompt can change the output.
* **Models do not see letters.** "strawberry" may arrive as a few chunks, not ten letters. Asking how many r's it has asks about characters *inside* those chunks: the model must infer them, not read them.
* **Numbers are cut at arbitrary points.** "12345" may become `123` `45`, depending on the tokenizer. This is one reason arithmetic is harder than it looks.
* **Unequal cost across languages.** The same message, not the same string: English "Hello, how are you?" and its translation can differ severalfold in token count, because a language thin in the tokenizer's corpus gets split into many small pieces.
* **Under-trained tokens.** The vocabulary comes from the tokenizer's corpus, but each token's embedding and output row are learned only from the model's training text. A token that was common in the tokenizer's corpus yet rare in the model's keeps a near-random vector, so prompts mentioning it can get incoherent or oddly evasive answers. GPT-2's `SolidGoldMagikarp` is the famous case: a Reddit username the tokenizer saw, but the model barely did.
* **Tokenizer and model are a pair.** Use the wrong tokenizer version and you get garbage with no error message. "The GPT-2 tokenizer" is three things together: the pre-tokenizer, the vocabulary, and the merge algorithm. Change any one and the IDs change.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [RNN and LSTM]({{ '/sequence-models/' | relative_url }}) | Sequential models pay for every step, so the choice of unit (characters vs words vs subwords) set how hard long sequences hurt |
| → | [Attention]({{ '/attention/' | relative_url }}) | *n* is the number of tokens. A more efficient tokenizer shrinks the *n*² grid directly |
| → | [The Transformer]({{ '/transformer/' | relative_url }}) | The embedding table is the first layer. Vocabulary size sets it and the output layer. In GPT-2 small it is nearly a third of all parameters |
| → | [Diffusion]({{ '/diffusion/' | relative_url }}) | Images get their own version of this step: pixels are cut into patches or compressed into latent codes before the model sees them |
| → | [Agents]({{ '/agents/' | relative_url }}) | The context window is measured in tokens. Tool-call formats rest on special tokens and templates |
| → | [Ops]({{ '/ops-landscape/' | relative_url }}) | Token counts drive cost and latency. The tokenizer version is part of the model artifact and must travel with it |

</details>

### Try it, then check yourself

This is a complete BPE trainer. It reproduces the table above.

```python
from collections import Counter

def merge_pair(syms, pair):
    out, i = [], 0
    while i < len(syms):
        if i < len(syms) - 1 and (syms[i], syms[i + 1]) == pair:
            out.append(syms[i] + syms[i + 1])
            i += 2
        else:
            out.append(syms[i])
            i += 1
    return out

def train_bpe(word_counts, num_merges):
    words = {w: list(w) for w in word_counts}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for w, syms in words.items():
            for pair in zip(syms, syms[1:]):
                pairs[pair] += word_counts[w]
        if not pairs:
            break
        top = max(pairs.values())
        best = min(p for p, c in pairs.items() if c == top)  # ties: alphabetical
        merges.append(best)
        words = {w: merge_pair(s, best) for w, s in words.items()}
    return merges

def encode(word, merges):
    syms = list(word)
    for pair in merges:
        syms = merge_pair(syms, pair)
    return syms

corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(corpus, 4)
print(merges)                     # [('e','s'), ('es','t'), ('l','o'), ('lo','w')]
print(encode("lowest", merges))   # ['low', 'est']
print(encode("newer", merges))    # ['n', 'e', 'w', 'e', 'r']
```

Then answer without looking back:

* Why are pairs counted *weighted by word frequency*, not once per distinct word?
* Change the budget to 7 merges. What does "newer" become? What does the vocabulary cost?
* A byte-level BPE has 100,000 merges and 5 special tokens. What is *V*?
* Why is `" cat"` a different token from `"cat"`?
* Why can't you swap a trained model's tokenizer for a "better" one?
* A language was rare in the tokenizer's corpus. What happens to its users, and why?

### Sources

* Hugging Face LLM Course, [Byte-Pair Encoding tokenization](https://huggingface.co/learn/llm-course/chapter6/5) - the worked example here follows it, with a full Python implementation.
* [simple_bpe](https://github.com/ratulb/simple_bpe) - a small, readable BPE tokenizer in Mojo, written for learning: it trains, encodes, decodes, saves and loads, and is slow on purpose.
* [mbpe](https://github.com/ratulb/mbpe) - a production BPE engine in Mojo, compatible with `tiktoken`'s vocabulary and file format; the pre-tokenizer is a compile-time trait, so GPT-2, GPT-4 and GPT-4o are three instantiations of one engine.
* [Tokens to Transformers in Mojo](https://ratulb.github.io/tokens-to-transformers/ch01/) - a full walkthrough of `simple_bpe` and `mbpe`, checked against GPT-2's published token IDs.
* [Language Models Don't See Text](https://ratulb.github.io/techcottage/2026/09/language-models-dont-see-text/) - why the model reads IDs, why the split happens before the merge, and how `mbpe` earns its speed.
