---
layout: default
title: From Tokens to Agents
---


A guide to modern AI systems: how text becomes tokens, how tokens become Transformers, and how Transformers became agents.

The thread that connects the pieces: each idea exists because the previous one hit a wall. Present it in that order and every design decision becomes a response to a problem you have just named.

{% include chapter_list.html %}

{:.cta}
[Start with Sequence Models →]({{ '/sequence-models/' | relative_url }})

[Companion primers]({{ '/appendix/' | relative_url }}) — deeper dives on BERT, MoE, SSMs, training, RLHF and more.

---

## The Big Picture

### The story in one paragraph

Text becomes numbers through [tokenization]({{ '/tokenization/' | relative_url }}). Early models read those numbers in order, carrying a running summary — the [sequence models]({{ '/sequence-models/' | relative_url }}). The summary forgot, could not be computed in parallel, and squeezed whole sentences through one vector. **[Attention]({{ '/attention/' | relative_url }})** fixed that: every token looks at every other token directly. Stacked into a repeatable block with positions, several heads, feed-forward layers and residual connections, it became the **[Transformer]({{ '/transformer/' | relative_url }})**, a recipe that scales. Images and video have no natural "next token", so a sibling recipe, **[diffusion]({{ '/diffusion/' | relative_url }})**, refines them out of noise - and the same recipe now runs on text, by masking tokens instead of noising them. A pretrained Transformer only continues text, so **[post-training]({{ '/post-training/' | relative_url }})** teaches it to follow instructions, reason and stay within bounds. Wrap that model in a loop with tools and memory and it can act: an **[agent]({{ '/agents/' | relative_url }})**. Once something acts, you must watch it, bound it and pay for it. That is **[Ops]({{ '/ops-landscape/' | relative_url }})**.

Every step is a response to the wall the previous step hit. If you can name the wall, you can reconstruct the design.

**Three questions to ask of any idea in this presentation:**

1. What wall did the previous idea hit?
2. What did this one change?
3. What did it cost?

### The map

<div class="fig"><svg viewBox="0 0 940 350" role="img" aria-label="Map of the presentation: each idea answers the wall that the previous one hit"><defs><marker id="f11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f11d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="70" width="130" height="56" rx="8" class="d-box"/><text x="75.0" y="95.0" text-anchor="middle" class="d-t">RNN / LSTM</text><text x="75.0" y="112.0" text-anchor="middle" class="d-ts">read in order</text><line x1="142" y1="98" x2="165" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="168" y="70" width="130" height="56" rx="8" class="d-box"/><text x="233.0" y="95.0" text-anchor="middle" class="d-t">Attention</text><text x="233.0" y="112.0" text-anchor="middle" class="d-ts">all-to-all</text><line x1="300" y1="98" x2="323" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="326" y="70" width="130" height="56" rx="8" class="d-hi"/><text x="391.0" y="95.0" text-anchor="middle" class="d-t">Transformer</text><text x="391.0" y="112.0" text-anchor="middle" class="d-ts">the block</text><line x1="458" y1="98" x2="481" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="484" y="70" width="130" height="56" rx="8" class="d-box"/><text x="549.0" y="95.0" text-anchor="middle" class="d-t">Post-training</text><text x="549.0" y="112.0" text-anchor="middle" class="d-ts">shape behavior</text><line x1="616" y1="98" x2="639" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="642" y="70" width="130" height="56" rx="8" class="d-box"/><text x="707.0" y="95.0" text-anchor="middle" class="d-t">Agents</text><text x="707.0" y="112.0" text-anchor="middle" class="d-ts">act with tools</text><line x1="774" y1="98" x2="797" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="800" y="70" width="130" height="56" rx="8" class="d-box"/><text x="865.0" y="95.0" text-anchor="middle" class="d-t">Ops</text><text x="865.0" y="112.0" text-anchor="middle" class="d-ts">keep it alive</text><text x="154" y="36" text-anchor="middle" class="d-wall">wall: slow, forgets,</text><text x="154" y="51" text-anchor="middle" class="d-wall">one-vector bottleneck</text><text x="312" y="36" text-anchor="middle" class="d-wall">wall: order-blind,</text><text x="312" y="51" text-anchor="middle" class="d-wall">(needs positional encoding)</text><text x="470" y="36" text-anchor="middle" class="d-wall">wall: a base model</text><text x="470" y="51" text-anchor="middle" class="d-wall">only continues text</text><text x="628" y="36" text-anchor="middle" class="d-wall">wall: it talks but</text><text x="628" y="51" text-anchor="middle" class="d-wall">never acts</text><text x="786" y="36" text-anchor="middle" class="d-wall">wall: cost, drift,</text><text x="786" y="51" text-anchor="middle" class="d-wall">loops, injection</text><rect x="326" y="180" width="130" height="56" rx="8" class="d-box"/><text x="391.0" y="205.0" text-anchor="middle" class="d-t">Diffusion</text><text x="391.0" y="222.0" text-anchor="middle" class="d-ts">from noise</text><line x1="391" y1="128" x2="391" y2="178" class="d-line" marker-end="url(#f11a)"/><text x="403" y="158" text-anchor="start" class="d-ts">same blocks, new recipe</text><rect x="10" y="292" width="410" height="46" rx="8" class="d-box"/><text x="215.0" y="312.0" text-anchor="middle" class="d-t">words to IDs</text><text x="215.0" y="329.0" text-anchor="middle" class="d-ts">text → token IDs</text><rect x="440" y="292" width="490" height="46" rx="8" class="d-box"/><text x="685.0" y="312.0" text-anchor="middle" class="d-t">word vectors</text><text x="685.0" y="329.0" text-anchor="middle" class="d-ts">IDs → vectors. Images get patches or latents instead.</text><line x1="75" y1="290" x2="75" y2="128" class="d-dashl" marker-end="url(#f11d)"/><line x1="233" y1="290" x2="233" y2="128" class="d-dashl" marker-end="url(#f11d)"/><line x1="391" y1="290" x2="391" y2="238" class="d-dashl" marker-end="url(#f11d)"/></svg><div class="figcap">The guide on one page. Each idea is a response to the wall the previous one hit. Tokenization and embeddings feed all of them.</div></div>

Read the orange text as the problem and the next box as the answer.

The order of topics follows the story, not the pipeline. A request actually flows the other way: tokenizer first, then the model, then the loop around it. [Tokenization]({{ '/tokenization/' | relative_url }}) sits after [Sequence Models]({{ '/sequence-models/' | relative_url }}) because the history makes more sense that way: you see what the sequence models struggled with before you meet the units they struggled over.

[Diffusion]({{ '/diffusion/' | relative_url }}) is the same recipe aimed at everything without a natural next token: images, and now text. It is where the Transformer becomes an engine inside another generative process, and where the generation loop changes shape.

<details markdown="block">
<summary>At a glance</summary>

| Layer | Picture it as | Core point |
|---|---|---|
| **[Tokenization]({{ '/tokenization/' | relative_url }})** | `unbelievable` → `un` `believ` `able` → IDs | The model sees IDs, not text. A tokenizer is a frozen statistical summary of its training corpus |
| **[Sequences (RNN, LSTM)]({{ '/sequence-models/' | relative_url }})** | Chain: x1 → h1 → x2 → h2 ... | One small state carried forward. Slow, forgetful, and a bottleneck. Gates helped, but the loop stayed |
| **[Embeddings]({{ '/word2vec/' | relative_url }})** | Token ID → one row of table E → vector | word2vec proved vectors carry meaning. In an LLM the table is learned end to end, not fitted separately |
| **[Attention]({{ '/attention/' | relative_url }})** | Every token reading every other | Direct paths, computed in parallel, at a cost that grows as *n*² |
| **[Transformer]({{ '/transformer/' | relative_url }})** | Attention → Add & Norm → Feed-forward → Add & Norm, repeated | Communicate, then compute. Training is parallel. Generation is one token at a time |
| **[Diffusion]({{ '/diffusion/' | relative_url }})** | Noisy → network → slightly cleaner, repeated (or masked → network → fewer masks) | Refine the whole output instead of writing it left to right. Images denoise from noise; text unmasks. Not next-token prediction |
| **[Post-training]({{ '/post-training/' | relative_url }})** | Base model → SFT → preference tuning → RL on checkable answers | Behavior, not knowledge. Pretraining supplies the facts. Post-training shapes how they are used |
| **[Agents]({{ '/agents/' | relative_url }})** | Goal → LLM → tool → observation → LLM ... | The model chooses, the harness acts. Reliability multiplies across steps |
| **[Ops]({{ '/ops-landscape/' | relative_url }})** | Staircase: DevOps → DataOps → MLOps → LLMOps → AgentOps | Each layer contains more uncertainty. Detect it, bound it, recover from it |

</details>

### A timeline

<div class="fig"><svg viewBox="0 0 880 205" role="img" aria-label="Timeline of milestones from the LSTM to MCP, equally spaced"><line x1="20" y1="104" x2="860" y2="104" class="d-acc"/><circle cx="80" cy="104" r="5" class="d-dot"/><line x1="80" y1="98" x2="80" y2="66" class="d-axis"/><text x="80" y="58" text-anchor="middle" class="d-h">1997</text><text x="80" y="26" text-anchor="middle" class="d-ts">LSTM: gates and a</text><text x="80" y="40" text-anchor="middle" class="d-ts">protected memory cell</text><circle cx="160" cy="104" r="5" class="d-dot"/><line x1="160" y1="110" x2="160" y2="132" class="d-axis"/><text x="160" y="148" text-anchor="middle" class="d-h">2014</text><text x="160" y="168" text-anchor="middle" class="d-ts">Attention added to</text><text x="160" y="182" text-anchor="middle" class="d-ts">RNN translation</text><circle cx="240" cy="104" r="5" class="d-dot"/><line x1="240" y1="98" x2="240" y2="66" class="d-axis"/><text x="240" y="58" text-anchor="middle" class="d-h">2017</text><text x="240" y="26" text-anchor="middle" class="d-ts">The Transformer</text><text x="240" y="40" text-anchor="middle" class="d-ts">replaces recurrence</text><circle cx="320" cy="104" r="5" class="d-dot"/><line x1="320" y1="110" x2="320" y2="132" class="d-axis"/><text x="320" y="148" text-anchor="middle" class="d-h">2018–19</text><text x="320" y="168" text-anchor="middle" class="d-ts">BERT and GPT-2:</text><text x="320" y="182" text-anchor="middle" class="d-ts">encoder, decoder-only</text><circle cx="400" cy="104" r="5" class="d-dot"/><line x1="400" y1="98" x2="400" y2="66" class="d-axis"/><text x="400" y="58" text-anchor="middle" class="d-h">2020</text><text x="400" y="26" text-anchor="middle" class="d-ts">DDPM: diffusion for</text><text x="400" y="40" text-anchor="middle" class="d-ts">high-quality images</text><circle cx="480" cy="104" r="5" class="d-dot"/><line x1="480" y1="110" x2="480" y2="132" class="d-axis"/><text x="480" y="148" text-anchor="middle" class="d-h">2021</text><text x="480" y="168" text-anchor="middle" class="d-ts">Latent diffusion:</text><text x="480" y="182" text-anchor="middle" class="d-ts">denoise in a latent</text><circle cx="560" cy="104" r="5" class="d-dot"/><line x1="560" y1="98" x2="560" y2="66" class="d-axis"/><text x="560" y="58" text-anchor="middle" class="d-h">2022</text><text x="560" y="26" text-anchor="middle" class="d-ts">InstructGPT (RLHF)</text><text x="560" y="40" text-anchor="middle" class="d-ts">and ReAct</text><circle cx="640" cy="104" r="5" class="d-dot"/><line x1="640" y1="110" x2="640" y2="132" class="d-axis"/><text x="640" y="148" text-anchor="middle" class="d-h">2023</text><text x="640" y="168" text-anchor="middle" class="d-ts">DPO, and Mamba:</text><text x="640" y="182" text-anchor="middle" class="d-ts">recurrence revived</text><circle cx="720" cy="104" r="5" class="d-dot"/><line x1="720" y1="98" x2="720" y2="66" class="d-axis"/><text x="720" y="58" text-anchor="middle" class="d-h">2024</text><text x="720" y="26" text-anchor="middle" class="d-ts">MCP: an open tool</text><text x="720" y="40" text-anchor="middle" class="d-ts">protocol for agents</text><circle cx="800" cy="104" r="5" class="d-dot"/><line x1="800" y1="110" x2="800" y2="132" class="d-axis"/><text x="800" y="148" text-anchor="middle" class="d-h">2025</text><text x="800" y="168" text-anchor="middle" class="d-ts">R1 (RLVR); MCP to</text><text x="800" y="182" text-anchor="middle" class="d-ts">the Linux Foundation</text></svg><div class="figcap">Milestones, in order. Equal spacing, not to scale. The recipes are older than they look, and the tooling is newer.</div></div>

Two things stand out. The core ideas (gates, attention, the Transformer, diffusion, learning from feedback) are from 1997 to 2023. The tooling around agents (tool protocols, tracing standards, evaluation practice) is from the last few years, and is still moving. When a detail in [Agents]({{ '/agents/' | relative_url }}) or [Ops]({{ '/ops-landscape/' | relative_url }}) looks dated, check the current spec. The *concepts* will hold.

<details markdown="block">
<summary>Nine ideas that recur</summary>

The same patterns show up in different costumes. Spotting them is the fastest way to connect the topics.

| Idea | In one line | Where it appears |
|---|---|---|
| **Loops** | Call a network repeatedly. Cost is calls × cost per call | RNN steps ([Sequence Models]({{ '/sequence-models/' | relative_url }})), token generation ([Transformer]({{ '/transformer/' | relative_url }})), denoising steps ([Diffusion]({{ '/diffusion/' | relative_url }})), sample-score-update in RL ([Post-Training]({{ '/post-training/' | relative_url }})), the agent loop ([Agents]({{ '/agents/' | relative_url }})) |
| **Repeated multiplication** | A factor below 1 shrinks to nothing. Above 1 it explodes. Only about 1.0 survives | Gradients through time ([Sequence Models]({{ '/sequence-models/' | relative_url }})), agent reliability over many steps ([Agents]({{ '/agents/' | relative_url }})) |
| **Additive paths** | Add a correction instead of overwriting | The LSTM cell ([Sequence Models]({{ '/sequence-models/' | relative_url }})), residual connections ([Transformer]({{ '/transformer/' | relative_url }})), the LoRA side path ([Post-Training]({{ '/post-training/' | relative_url }})) |
| **The cost of looking at everything** | Comparing all pairs grows as *n*² | The attention grid ([Attention]({{ '/attention/' | relative_url }})), context length ([Transformer]({{ '/transformer/' | relative_url }})), image patches ([Diffusion]({{ '/diffusion/' | relative_url }})), agent histories ([Agents]({{ '/agents/' | relative_url }})), the KV cache ([Ops]({{ '/ops-landscape/' | relative_url }})) |
| **Compress, then work** | Do the heavy work in a smaller space | Tokens and embeddings ([Tokenization]({{ '/tokenization/' | relative_url }})), VAE latents ([Diffusion]({{ '/diffusion/' | relative_url }})), low-rank adapters ([Post-Training]({{ '/post-training/' | relative_url }})), context compaction ([Agents]({{ '/agents/' | relative_url }})) |
| **Build one part, freeze it, build on top** | A fixed front end, a learned back end | The tokenizer ([Tokenization]({{ '/tokenization/' | relative_url }})), the VAE ([Diffusion]({{ '/diffusion/' | relative_url }})), the frozen reference model ([Post-Training]({{ '/post-training/' | relative_url }})), pinned model versions and release bundles ([Ops]({{ '/ops-landscape/' | relative_url }})) |
| **Three kinds of memory** | A fixed state, a full visible context, or external text | RNN hidden state ([Sequence Models]({{ '/sequence-models/' | relative_url }})), attention and the KV cache ([Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }})), agent memory and RAG ([Agents]({{ '/agents/' | relative_url }})) |
| **Proxies get gamed** | A measurable stand-in for what you want will be optimized against | Reward hacking and length bias ([Post-Training]({{ '/post-training/' | relative_url }})), image metrics that miss prompt fidelity ([Diffusion]({{ '/diffusion/' | relative_url }})), biased LLM judges ([Ops]({{ '/ops-landscape/' | relative_url }})) |
| **Uncertainty grows up the stack** | From deterministic code to systems that choose their own path | [Ops]({{ '/ops-landscape/' | relative_url }}), layer by layer |

</details>

<details markdown="block">
<summary>Numbers worth remembering</summary>

Each of these is derived in its topic. Together they give a feel for the scale.

| Quantity | Value | Topic |
|---|---|---|
| GPT-2 small | width *d* = 768, 12 blocks, vocabulary 50,257, about 124 million parameters | [Transformer]({{ '/transformer/' | relative_url }}) |
| One Transformer block | about 12*d*² parameters | [Transformer]({{ '/transformer/' | relative_url }}) |
| GPT-2's vocabulary | 256 bytes + 50,000 merges + 1 end-of-text token | [Tokenization]({{ '/tokenization/' | relative_url }}) |
| Attention score grid | 1,000 tokens → 1 million scores. 100,000 tokens → 10 billion | [Attention]({{ '/attention/' | relative_url }}) |
| Repeated multiplication | 0.9 per step over 100 steps ≈ 0.00003. 0.99 per step ≈ 0.37 | [Sequence Models]({{ '/sequence-models/' | relative_url }}) |
| Latent compression | 786,432 pixel values → 16,384 latent values, 48 times fewer | [Diffusion]({{ '/diffusion/' | relative_url }}) |
| Diffusion cost | 50 steps with guidance = 100 network passes per image | [Diffusion]({{ '/diffusion/' | relative_url }}) |
| InstructGPT | A 1.3B model preferred over the 175B GPT-3, with 100 times fewer parameters. The RL stage used under 2% of pretraining compute | [Post-Training]({{ '/post-training/' | relative_url }}) |
| LoRA | 65,536 trained numbers instead of 16,777,216 for one matrix, 256 times fewer | [Post-Training]({{ '/post-training/' | relative_url }}) |
| Thinking cost | 5,000 reasoning tokens vs 200 is 25 times the tokens, about 35 s vs 1.4 s at a 140 tokens/s ceiling | [Post-Training]({{ '/post-training/' | relative_url }}) |
| Agent reliability | 95% per step over 20 steps ≈ 36% | [Agents]({{ '/agents/' | relative_url }}) |
| Agent token reads | A 10-step run reads 42,500 tokens to build a 6,500-token context | [Agents]({{ '/agents/' | relative_url }}) |
| KV cache, 7B model | about 0.5 MB per token, about 2.1 GB per 4,096-token request, about 30 requests on an 80 GB GPU | [Ops]({{ '/ops-landscape/' | relative_url }}) |
| Decode speed ceiling | 14 GB of weights at 2 TB/s → about 140 tokens per second per request | [Ops]({{ '/ops-landscape/' | relative_url }}) |

</details>

### Notation used throughout

| Symbol | Meaning | Topic |
|---|---|---|
| *n* | Number of tokens in the context | [Attention]({{ '/attention/' | relative_url }}) |
| *d* | Width of an embedding or hidden vector | [Tokenization]({{ '/tokenization/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) |
| *V* | Vocabulary size | [Tokenization]({{ '/tokenization/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) |
| *h*, `d_k` | Number of attention heads, and the width per head (*d / h*) | [Transformer]({{ '/transformer/' | relative_url }}) |
| *N* | Number of stacked blocks | [Transformer]({{ '/transformer/' | relative_url }}) |
| Q, K, V | Queries, keys and values | [Attention]({{ '/attention/' | relative_url }}) |
| *x*(t), *h*(t) | Input and hidden state at step *t* of an RNN | [Sequence Models]({{ '/sequence-models/' | relative_url }}) |
| *T*, *t*, ᾱ | Diffusion steps, the current step, and the share of signal left | [Diffusion]({{ '/diffusion/' | relative_url }}) |
| β | Strength of the KL leash in RLHF, and the temperature in DPO | [Post-Training]({{ '/post-training/' | relative_url }}) |
| *G* | Number of answers sampled per prompt in GRPO | [Post-Training]({{ '/post-training/' | relative_url }}) |
| *r* | A reward in RLHF, and the rank of a LoRA update | [Post-Training]({{ '/post-training/' | relative_url }}) |
| *p* | Per-step reliability of an agent | [Agents]({{ '/agents/' | relative_url }}) |

Three clashes to watch. *V* means vocabulary size in [Tokenization]({{ '/tokenization/' | relative_url }}) and the [Transformer]({{ '/transformer/' | relative_url }}), and V means the value matrix in [Attention]({{ '/attention/' | relative_url }}). *t* is a position in a sequence in [Sequence Models]({{ '/sequence-models/' | relative_url }}), but a noise level in [Diffusion]({{ '/diffusion/' | relative_url }}). And *r* means a reward score in one place and a rank in another. Context makes each clear.

### How to use this presentation

| If you want... | Present |
|---|---|
| The 15-minute tour | Big Picture, then [Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}), [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}) |
| The 45–60 minute deep dive | Big Picture, [Tokenization]({{ '/tokenization/' | relative_url }}), [Sequence Models]({{ '/sequence-models/' | relative_url }}), [Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}), [Diffusion]({{ '/diffusion/' | relative_url }}), [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) |
| To see why Transformers exist | [Sequence Models]({{ '/sequence-models/' | relative_url }}), [Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) |
| To see how text enters a model | [Tokenization]({{ '/tokenization/' | relative_url }}), then [Transformer]({{ '/transformer/' | relative_url }}) |
| To see how assistants and reasoning models are made | [Transformer]({{ '/transformer/' | relative_url }}), then [Post-Training]({{ '/post-training/' | relative_url }}) |
| To build or run LLM applications | [Transformer]({{ '/transformer/' | relative_url }}), [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) |
| To understand image and video generation | [Attention]({{ '/attention/' | relative_url }}) and [Transformer]({{ '/transformer/' | relative_url }}) first, then [Diffusion]({{ '/diffusion/' | relative_url }}) |
| To test yourself | [Self-Check Exercises]({{ '/exercises/' | relative_url }}), then revisit the topic each miss points to |

Most topics end the same way: a collapsible **Connecting the dots** table that links the topic to its neighbors, and a **Try it** block with code you can run and questions to answer from memory. Self-Check Exercises is the exception — it is those questions, collected in one place.

### Not covered yet

This presentation follows the thread from tokens to agents. It leaves out several large topics that a complete picture would include:

* **Pretraining at scale:** data pipelines, scaling laws, and how training is distributed over many GPUs.
* **Post-training in depth:** how preference data is collected, safety training and red-teaming, and [distilling]({{ '/extras/distillation/' | relative_url }}) a large model's behavior into a small one. Post-Training covers the methods, not the data work around them.
* **Efficiency:** mixture-of-experts, quantization, speculative decoding. (LoRA is in [Post-Training]({{ '/post-training/' | relative_url }}).)
* **Multimodal language models:** models that read images and audio as well as text.
* **Evaluation in depth:** benchmarks, contamination, and judging model quality.

Each could be added as a topic.

### Key sources to cite

* Hochreiter and Schmidhuber, *Long Short-Term Memory* (1997)
* Bahdanau, Cho and Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014) [In short →]({{ '/extras/paper-gists/' | relative_url }}#bahdanau2014)
* Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) [In short →]({{ '/extras/paper-gists/' | relative_url }}#vaswani2017)
* Ho, Jain and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) [In short →]({{ '/extras/paper-gists/' | relative_url }}#ho2020)
* Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022)
* Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#yao2022)
* DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)
* Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents)

Each topic lists its own sources where it has them.
