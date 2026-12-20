---
layout: chapter
title: "Sequence Models: RNN and LSTM"
chapter: 2
permalink: /sequence-models/
description: >
  Recurrence, the running summary, vanishing gradients, and the LSTM gates that fixed them.
---

### In 60 seconds
Language is a **sequence**. Order matters ("dog bites man" is not "man bites dog"). Length varies. A model has to read inputs of any length using a fixed set of weights.

The first serious answer was **recurrence**: read one token at a time and carry a summary forward. It worked well enough to power the first generation of neural translation and speech systems.

**The story in three beats:**

1. **A fixed-size running summary forgets.** Each step multiplies the old state by about one half, then squashes it.
2. **The LSTM protects memory.** Its cell is updated by adding, so a forget gate near 1 keeps the signal — and the gradient — alive.
3. **Attention fixes the bottleneck, and the Transformer drops recurrence.** Every token stays visible, but inference state grows: the KV cache.

Its failures are the reason everything in [Attention]({{ '/attention/' | relative_url }}) and the [Transformer]({{ '/transformer/' | relative_url }}) exists. Read this topic as a list of problems, because attention is the answer to each.

Each token arrives as a vector. [Tokenization]({{ '/tokenization/' | relative_url }}) explains how text becomes those vectors.

<details markdown="block" class="sec" id="idea-running-summary" open>
<summary><span class="t">The idea: a running summary</span><span class="k">One cell, reused at every step; the state is the only memory.</span></summary>

<p class="say"><strong>Say it:</strong> An RNN reads one token at a time and rewrites a fixed-size notepad.</p>

An RNN keeps a **hidden state** *h*: a vector of fixed size. It is the model's memory. At every step it reads the new token *x* and rewrites the state:

```
h(t) = tanh( W_x · x(t) + W_h · h(t-1) + b )
```

Think of reading a book one word at a time with a notepad of fixed size. After each word you rewrite the notepad. You never get to look back at the book.

<div class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="An RNN unrolled over four time steps"><defs><marker id="f21a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f21r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><line x1="20" y1="155" x2="98" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="36" y="146" text-anchor="middle" class="d-ts">h0 = 0</text><rect x="100" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="150.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="150" y1="222" x2="150" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="115" y="224" width="70" height="30" rx="8" class="d-box"/><text x="150.0" y="244.0" text-anchor="middle" class="d-t">The</text><text x="150" y="271" text-anchor="middle" class="d-ts">x1</text><line x1="150" y1="128" x2="150" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="125" y="54" width="50" height="30" rx="8" class="d-box"/><text x="150.0" y="74.0" text-anchor="middle" class="d-t">y1</text><line x1="202" y1="155" x2="278" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="240" y="146" text-anchor="middle" class="d-t">h1</text><rect x="280" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="330.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="330" y1="222" x2="330" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="295" y="224" width="70" height="30" rx="8" class="d-box"/><text x="330.0" y="244.0" text-anchor="middle" class="d-t">cat</text><text x="330" y="271" text-anchor="middle" class="d-ts">x2</text><line x1="330" y1="128" x2="330" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="305" y="54" width="50" height="30" rx="8" class="d-box"/><text x="330.0" y="74.0" text-anchor="middle" class="d-t">y2</text><line x1="382" y1="155" x2="458" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="420" y="146" text-anchor="middle" class="d-t">h2</text><rect x="460" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="510.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="510" y1="222" x2="510" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="475" y="224" width="70" height="30" rx="8" class="d-box"/><text x="510.0" y="244.0" text-anchor="middle" class="d-t">sat</text><text x="510" y="271" text-anchor="middle" class="d-ts">x3</text><line x1="510" y1="128" x2="510" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="485" y="54" width="50" height="30" rx="8" class="d-box"/><text x="510.0" y="74.0" text-anchor="middle" class="d-t">y3</text><line x1="562" y1="155" x2="638" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="600" y="146" text-anchor="middle" class="d-t">h3</text><rect x="640" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="690.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="690" y1="222" x2="690" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="655" y="224" width="70" height="30" rx="8" class="d-box"/><text x="690.0" y="244.0" text-anchor="middle" class="d-t">down</text><text x="690" y="271" text-anchor="middle" class="d-ts">x4</text><line x1="690" y1="128" x2="690" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="665" y="54" width="50" height="30" rx="8" class="d-box"/><text x="690.0" y="74.0" text-anchor="middle" class="d-t">y4</text><line x1="742" y1="155" x2="774" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="758" y="146" text-anchor="middle" class="d-t">h4</text><text x="390" y="292" text-anchor="middle" class="d-ts">The same cell, with the same weights, is reused at every step. The accent arrows carry the memory.</text></svg><div class="figcap">An RNN unrolled over four steps. One cell, reused. The hidden state is the only thing passed forward.</div></div>

Two properties define an RNN:

* **Shared weights.** The same `W_x` and `W_h` are used at every step. That is how one set of weights handles any length.
* **State is the only memory.** Whatever the next step needs must fit inside *h*.

For language modeling, the model reads tokens 1 to *t* and predicts token *t+1*. This is the same objective that the [Transformer]({{ '/transformer/' | relative_url }}) uses.

</details>

<details markdown="block" class="sec" id="worked-example">
<summary><span class="t">A worked example: a tiny RNN forgets</span><span class="k">Step 1's signal is almost gone by step 5. Nothing decided to forget; the arithmetic did.</span></summary>

<p class="say"><strong>Say it:</strong> Each step multiplies the old state by one half, then squashes it.</p>

Use the smallest possible RNN: one number as state, with `h(t) = tanh(1.0 · x(t) + 0.5 · h(t-1))` and `h(0) = 0`.

Feed it a strong signal at step 1, then nothing. Every number below passes through `tanh` — the nested note at the end of this section pins that function down.

**The numbers.** Start from `h(0) = 0`. Each step computes `z(t) = 1.0 · x(t) + 0.5 · h(t-1)`, then `h(t) = tanh(z(t))`:

| Step | Input x | z = x + 0.5·h(t-1) | State h = tanh(z) | Derivative 1 - h² | Factor 0.5·(1 - h²) |
|---|---|---|---|---|---|
| 1 | 2 | 2.0000 | 0.9640 | 0.0707 | 0.0353 |
| 2 | 0 | 0.4820 | 0.4479 | 0.7994 | 0.3997 |
| 3 | 0 | 0.2239 | 0.2203 | 0.9515 | 0.4757 |
| 4 | 0 | 0.1101 | 0.1097 | 0.9880 | 0.4940 |
| 5 | 0 | 0.0548 | 0.0548 | 0.9970 | 0.4985 |

Step 1 by hand, from the long form: `z = 1.0·2 + 0.5·0 = 2`, and `tanh(2) = (e² - e⁻²)/(e² + e⁻²) = (7.3891 - 0.1353)/(7.3891 + 0.1353) = 0.9640`.

The signal from step 1 is nearly gone by step 5. Nothing decided to forget. The arithmetic did: each step multiplies the old state by one half, then squashes it.

Now the same thing in reverse. When the model learns, the error signal must travel *back* from step 5 to step 1. Crossing one step multiplies it by that step's derivative times the weight, `W_h × (1 - h²)` - the last column. From step 5 to step 1 is four crossings, through the `tanh` of steps 5, 4, 3 and 2:

```
0.4985 × 0.4940 × 0.4757 × 0.3997 = 0.0468
```

The gradient reaching step 1 is under 5% of its original size. Step 1's own factor, 0.0353, is not in the product: it would apply only if the gradient kept travelling from step 1 to step 0.

Notice why the factors sit near 0.5 and not near 1. From step 2 on, the state has decayed enough that `tanh` is in its near-linear zone, `1 - h² ≈ 1`, so the weight 0.5 does the shrinking. Step 1 itself, saturated at 0.9640, has the smallest derivative of all - if the state stayed saturated, the product would collapse even faster.

For a sequence of *k* steps the product is roughly `0.5^k`: `0.5^10 ≈ 0.001`. That single line is the vanishing gradient. And if `|W_h|` were greater than 1, the factors could exceed 1 and the same product would grow - the exploding gradient.

<details markdown="block" class="sec" id="pin-down-tanh">
<summary><span class="t">Pin down tanh</span><span class="k">Bounded in (-1, 1); its derivative is at most 1, and near 0 where it saturates.</span></summary>

*Formula and equivalent forms.*

```
tanh(x) = (e^x - e^-x) / (e^x + e^-x)
        = (e^(2x) - 1) / (e^(2x) + 1)   multiply top and bottom by e^x
        = sinh(x) / cosh(x)            hyperbolic sine over hyperbolic cosine
```

*Squashing.* Whatever goes in, the output is stuck in a fixed range:

* **Bounded.** `-1 < tanh(x) < 1` for every finite `x`, and it never reaches either end. `tanh(0) = 0`, and it is odd: `tanh(-x) = -tanh(x)`.
* **Monotonic.** Strictly increasing: a bigger input always gives a bigger output.
* **Saturating.** The larger `|x|`, the closer to ±1 and the flatter the curve: `tanh(1) = 0.7616`, `tanh(2) = 0.9640`, `tanh(3) = 0.9951`.
* **Near-linear at 0.** The slope at the origin is exactly 1, so small inputs pass through almost unchanged.

That is what "squashing" means: the RNN state can never blow up, because each step rewrites it inside (-1, 1). The price is that it can never store more than a bounded amount either.

*Derivative.* From the quotient rule on the formula above:

```
d/dx tanh(x) = 1 - tanh(x)^2 = sech(x)^2
```

Two readings matter later. The derivative is **at most 1**, reached at `x = 0`. On its own it can only shrink a gradient, never amplify it - any amplification has to come from the weight. And where `tanh` saturates, `h` is near ±1 and the derivative is near 0.

</details>

</details>

<details markdown="block" class="sec" id="training-vanishing-gradient">
<summary><span class="t">Training and the vanishing gradient</span><span class="k">The gradient is a product of k factors: below 1 it vanishes, above 1 it explodes.</span></summary>

<p class="say"><strong>Say it:</strong> Shared weights compound — the same matrix, raised to a high power.</p>

RNNs are trained by **backpropagation through time (BPTT)**. Unroll the loop across the sequence (the unrolled diagram above), and you get a very deep network in which every layer shares the same weights. Then run ordinary backpropagation through it.

The gradient from step *t* back to step *t-k* is a product of *k* factors. If they are typically below 1, the product shrinks. If above 1, it grows.

<div class="fig"><svg viewBox="0 0 830 345" role="img" aria-label="Repeated multiplication by 0.9, 1.0 and 1.1 over 100 steps on a log scale"><line x1="100" y1="265.0" x2="610" y2="265.0" class="d-axis"/><text x="90" y="269.0" text-anchor="end" class="d-ts">10⁻⁴</text><line x1="100" y1="215.0" x2="610" y2="215.0" class="d-axis"/><text x="90" y="219.0" text-anchor="end" class="d-ts">10⁻²</text><line x1="100" y1="165.0" x2="610" y2="165.0" class="d-axis"/><text x="90" y="169.0" text-anchor="end" class="d-ts">1</text><line x1="100" y1="115.0" x2="610" y2="115.0" class="d-axis"/><text x="90" y="119.0" text-anchor="end" class="d-ts">10²</text><line x1="100" y1="65.0" x2="610" y2="65.0" class="d-axis"/><text x="90" y="69.0" text-anchor="end" class="d-ts">10⁴</text><text x="100.0" y="310" text-anchor="middle" class="d-ts">0</text><text x="227.5" y="310" text-anchor="middle" class="d-ts">25</text><text x="355.0" y="310" text-anchor="middle" class="d-ts">50</text><text x="482.5" y="310" text-anchor="middle" class="d-ts">75</text><text x="610.0" y="310" text-anchor="middle" class="d-ts">100</text><text x="355.0" y="332" text-anchor="middle" class="d-t">steps back in time (k)</text><text x="22" y="165.0" text-anchor="middle" class="d-t" transform="rotate(-90 22 165.0)">size of the signal (log scale)</text><polyline points="100.0,165.0 105.1,166.1 110.2,167.3 115.3,168.4 120.4,169.6 125.5,170.7 130.6,171.9 135.7,173.0 140.8,174.2 145.9,175.3 151.0,176.4 156.1,177.6 161.2,178.7 166.3,179.9 171.4,181.0 176.5,182.2 181.6,183.3 186.7,184.4 191.8,185.6 196.9,186.7 202.0,187.9 207.1,189.0 212.2,190.2 217.3,191.3 222.4,192.5 227.5,193.6 232.6,194.7 237.7,195.9 242.8,197.0 247.9,198.2 253.0,199.3 258.1,200.5 263.2,201.6 268.3,202.7 273.4,203.9 278.5,205.0 283.6,206.2 288.7,207.3 293.8,208.5 298.9,209.6 304.0,210.8 309.1,211.9 314.2,213.0 319.3,214.2 324.4,215.3 329.5,216.5 334.6,217.6 339.7,218.8 344.8,219.9 349.9,221.1 355.0,222.2 360.1,223.3 365.2,224.5 370.3,225.6 375.4,226.8 380.5,227.9 385.6,229.1 390.7,230.2 395.8,231.3 400.9,232.5 406.0,233.6 411.1,234.8 416.2,235.9 421.3,237.1 426.4,238.2 431.5,239.4 436.6,240.5 441.7,241.6 446.8,242.8 451.9,243.9 457.0,245.1 462.1,246.2 467.2,247.4 472.3,248.5 477.4,249.7 482.5,250.8 487.6,251.9 492.7,253.1 497.8,254.2 502.9,255.4 508.0,256.5 513.1,257.7 518.2,258.8 523.3,259.9 528.4,261.1 533.5,262.2 538.6,263.4 543.7,264.5 548.8,265.7 553.9,266.8 559.0,268.0 564.1,269.1 569.2,270.2 574.3,271.4 579.4,272.5 584.5,273.7 589.6,274.8 594.7,276.0 599.8,277.1 604.9,278.2 610.0,279.4" class="d-curve"/><polyline points="100.0,165.0 105.1,165.0 110.2,165.0 115.3,165.0 120.4,165.0 125.5,165.0 130.6,165.0 135.7,165.0 140.8,165.0 145.9,165.0 151.0,165.0 156.1,165.0 161.2,165.0 166.3,165.0 171.4,165.0 176.5,165.0 181.6,165.0 186.7,165.0 191.8,165.0 196.9,165.0 202.0,165.0 207.1,165.0 212.2,165.0 217.3,165.0 222.4,165.0 227.5,165.0 232.6,165.0 237.7,165.0 242.8,165.0 247.9,165.0 253.0,165.0 258.1,165.0 263.2,165.0 268.3,165.0 273.4,165.0 278.5,165.0 283.6,165.0 288.7,165.0 293.8,165.0 298.9,165.0 304.0,165.0 309.1,165.0 314.2,165.0 319.3,165.0 324.4,165.0 329.5,165.0 334.6,165.0 339.7,165.0 344.8,165.0 349.9,165.0 355.0,165.0 360.1,165.0 365.2,165.0 370.3,165.0 375.4,165.0 380.5,165.0 385.6,165.0 390.7,165.0 395.8,165.0 400.9,165.0 406.0,165.0 411.1,165.0 416.2,165.0 421.3,165.0 426.4,165.0 431.5,165.0 436.6,165.0 441.7,165.0 446.8,165.0 451.9,165.0 457.0,165.0 462.1,165.0 467.2,165.0 472.3,165.0 477.4,165.0 482.5,165.0 487.6,165.0 492.7,165.0 497.8,165.0 502.9,165.0 508.0,165.0 513.1,165.0 518.2,165.0 523.3,165.0 528.4,165.0 533.5,165.0 538.6,165.0 543.7,165.0 548.8,165.0 553.9,165.0 559.0,165.0 564.1,165.0 569.2,165.0 574.3,165.0 579.4,165.0 584.5,165.0 589.6,165.0 594.7,165.0 599.8,165.0 604.9,165.0 610.0,165.0" class="d-mid"/><polyline points="100.0,165.0 105.1,164.0 110.2,162.9 115.3,161.9 120.4,160.9 125.5,159.8 130.6,158.8 135.7,157.8 140.8,156.7 145.9,155.7 151.0,154.7 156.1,153.6 161.2,152.6 166.3,151.5 171.4,150.5 176.5,149.5 181.6,148.4 186.7,147.4 191.8,146.4 196.9,145.3 202.0,144.3 207.1,143.3 212.2,142.2 217.3,141.2 222.4,140.2 227.5,139.1 232.6,138.1 237.7,137.1 242.8,136.0 247.9,135.0 253.0,134.0 258.1,132.9 263.2,131.9 268.3,130.9 273.4,129.8 278.5,128.8 283.6,127.7 288.7,126.7 293.8,125.7 298.9,124.6 304.0,123.6 309.1,122.6 314.2,121.5 319.3,120.5 324.4,119.5 329.5,118.4 334.6,117.4 339.7,116.4 344.8,115.3 349.9,114.3 355.0,113.3 360.1,112.2 365.2,111.2 370.3,110.2 375.4,109.1 380.5,108.1 385.6,107.1 390.7,106.0 395.8,105.0 400.9,103.9 406.0,102.9 411.1,101.9 416.2,100.8 421.3,99.8 426.4,98.8 431.5,97.7 436.6,96.7 441.7,95.7 446.8,94.6 451.9,93.6 457.0,92.6 462.1,91.5 467.2,90.5 472.3,89.5 477.4,88.4 482.5,87.4 487.6,86.4 492.7,85.3 497.8,84.3 502.9,83.2 508.0,82.2 513.1,81.2 518.2,80.1 523.3,79.1 528.4,78.1 533.5,77.0 538.6,76.0 543.7,75.0 548.8,73.9 553.9,72.9 559.0,71.9 564.1,70.8 569.2,69.8 574.3,68.8 579.4,67.7 584.5,66.7 589.6,65.7 594.7,64.6 599.8,63.6 604.9,62.6 610.0,61.5" class="d-warn"/><text x="620" y="65.51828710443732" text-anchor="start" class="d-t">× 1.1 per step: explodes</text><text x="620" y="169.0" text-anchor="start" class="d-t">× 1.0: the knife edge</text><text x="620" y="283.3937264016878" text-anchor="start" class="d-t">× 0.9 per step: vanishes</text></svg><div class="figcap">The same number multiplied again and again. Backpropagation through time does exactly this to the gradient.</div></div>

The same number, multiplied repeatedly:

| Factor per step | After 10 steps | After 50 steps | After 100 steps |
|---|---|---|---|
| 0.9 | 0.35 | 0.005 | 0.00003 |
| 1.0 | 1 | 1 | 1 |
| 1.1 | 2.6 | 117 | 13,781 |

Only a factor near 1.0 keeps a signal alive, and nothing in training holds it there.

Why is this worse than in an ordinary deep network? Because the weights are *shared*. The same matrix is applied again and again, so its effect compounds, like `W` raised to a high power. In a feed-forward network each layer has different weights, and the factors vary.

Two consequences:

* **Vanishing gradients.** Early tokens stop influencing learning. The model cannot connect a word to something 50 steps earlier.
* **Exploding gradients.** Updates become huge and training diverges. The standard fix is **gradient clipping**: cap the gradient's size.

How far back a step needs to look decides how bad this gets. "The clouds are in the ___" needs only the last few tokens. "I grew up in France ... I speak fluent ___" needs a token from far back: recent context narrows it to a language, but only France picks French. In theory the state can carry that; in practice, as the gap grows, the gradient shrinks and the model fails to learn the connection (Olah, 2015).

Clipping solves exploding. Nothing so cheap solves vanishing. That needed a new architecture.

A common workaround is **truncated BPTT**: backpropagate through only the last *K* steps. It is cheap, and it caps how far back learning can reach.

</details>

<details markdown="block" class="sec" id="two-more-limits">
<summary><span class="t">Two more limits: sequential and bottlenecked</span><span class="k">RNNs cannot parallelise, and squeeze everything through one vector.</span></summary>

<p class="say"><strong>Say it:</strong> Step t needs step t-1, and classic translation handed the decoder one fixed-size vector for the whole source sentence.</p>

**It cannot run in parallel.** Step *t* needs `h(t-1)`, which needs `h(t-2)`, and so on. A GPU is built to do thousands of things at once, and an RNN hands it one step at a time. Training time grows with sequence length.

**One vector carries everything.** In the classic translation setup, an encoder RNN reads the whole source sentence. Its final state is handed to a decoder RNN, which writes the translation. That final state is one fixed-size vector, whether the sentence has 5 words or 50. Quality dropped as sentences got longer.

<div class="fig"><svg viewBox="0 0 830 236" role="img" aria-label="Encoder-decoder RNN with a single context vector, and attention looking back at every encoder state"><defs><marker id="f23a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f23r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="62" width="82" height="46" rx="8" class="d-box"/><text x="51.0" y="90.0" text-anchor="middle" class="d-t">The</text><rect x="108" y="62" width="82" height="46" rx="8" class="d-box"/><text x="149.0" y="90.0" text-anchor="middle" class="d-t">cat</text><rect x="206" y="62" width="82" height="46" rx="8" class="d-box"/><text x="247.0" y="90.0" text-anchor="middle" class="d-t">sat</text><rect x="304" y="62" width="82" height="46" rx="8" class="d-box"/><text x="345.0" y="90.0" text-anchor="middle" class="d-t">down</text><line x1="94" y1="85" x2="105" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="192" y1="85" x2="203" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="290" y1="85" x2="301" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="388" y1="85" x2="400" y2="85" class="d-line" marker-end="url(#f23a)"/><rect x="402" y="56" width="110" height="58" rx="8" class="d-hi"/><text x="457.0" y="82.0" text-anchor="middle" class="d-t">one vector</text><text x="457.0" y="99.0" text-anchor="middle" class="d-ts">whole sentence</text><line x1="514" y1="85" x2="537" y2="85" class="d-line" marker-end="url(#f23a)"/><rect x="540" y="62" width="82" height="46" rx="8" class="d-box"/><text x="581.0" y="90.0" text-anchor="middle" class="d-t">y1</text><rect x="638" y="62" width="82" height="46" rx="8" class="d-box"/><text x="679.0" y="90.0" text-anchor="middle" class="d-t">y2</text><rect x="736" y="62" width="82" height="46" rx="8" class="d-box"/><text x="777.0" y="90.0" text-anchor="middle" class="d-t">y3</text><line x1="624" y1="85" x2="635" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="722" y1="85" x2="733" y2="85" class="d-line" marker-end="url(#f23a)"/><text x="173" y="48" text-anchor="middle" class="d-h">Encoder RNN reads the source</text><text x="457" y="40" text-anchor="middle" class="d-h">bottleneck</text><text x="681" y="48" text-anchor="middle" class="d-h">Decoder RNN writes the output</text><path d="M51 110 Q352 240 652 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M149 110 Q410 223 670 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M247 110 Q468 205 688 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M345 110 Q526 187 706 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><text x="415" y="218" text-anchor="middle" class="d-ts">Attention (added to RNNs in 2014): a decoder step may look back at every encoder state</text></svg><div class="figcap">The encoder-decoder RNN forces the whole source sentence through one vector. Attention was added to fix that.</div></div>

The fix, proposed in 2014, was to let the decoder look back at *every* encoder state and weight them by relevance. That is attention. It first appeared as an add-on to RNNs. Three years later the Transformer showed that the RNN underneath was no longer needed ([Attention]({{ '/attention/' | relative_url }}) and [Transformer]({{ '/transformer/' | relative_url }})).

</details>

<details markdown="block" class="sec" id="lstm-gates" open>
<summary><span class="t">LSTM: gates and a conveyor belt</span><span class="k">The cell is updated by adding, so a gate near 1 keeps the signal alive.</span></summary>

<p class="say"><strong>Say it:</strong> Protect the memory on a conveyor belt, then reveal only part of it.</p>

The **LSTM** (1997, with the forget gate added in 2000) attacks vanishing gradients directly. It adds a second state, the **cell state** *c*, which acts as protected long-term memory. The hidden state *h* is the working output.

Three **gates** control the cell. Each gate outputs numbers between 0 and 1 for every memory slot, like a dimmer switch.

* **Forget gate:** how much of the old memory to keep.
* **Input gate:** how much of the new candidate to write.
* **Output gate:** how much of the memory to reveal.

<div class="fig"><svg viewBox="0 0 780 360" role="img" aria-label="LSTM cell with forget, input and output gates acting on a cell state conveyor belt"><defs><marker id="f24a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f24r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><line x1="20" y1="70" x2="736" y2="70" class="d-acc" marker-end="url(#f24r)"/><text x="20" y="44" text-anchor="start" class="d-h">cell state c(t-1)</text><text x="740" y="44" text-anchor="end" class="d-h">c(t)</text><circle cx="200" cy="70" r="14" class="d-box"/><text x="200" y="75" text-anchor="middle" class="d-t">×</text><text x="200" y="46" text-anchor="middle" class="d-ts">forget old</text><rect x="158" y="200" width="84" height="46" rx="8" class="d-box"/><text x="200.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="200.0" y="237.0" text-anchor="middle" class="d-ts">forget</text><line x1="200" y1="198" x2="200" y2="86" class="d-line" marker-end="url(#f24a)"/><circle cx="360" cy="140" r="14" class="d-box"/><text x="360" y="145" text-anchor="middle" class="d-t">×</text><circle cx="360" cy="70" r="14" class="d-box"/><text x="360" y="75" text-anchor="middle" class="d-t">+</text><text x="360" y="46" text-anchor="middle" class="d-ts">write new</text><rect x="278" y="200" width="84" height="46" rx="8" class="d-box"/><text x="320.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="320.0" y="237.0" text-anchor="middle" class="d-ts">input</text><rect x="398" y="200" width="84" height="46" rx="8" class="d-box"/><text x="440.0" y="220.0" text-anchor="middle" class="d-t">tanh</text><text x="440.0" y="237.0" text-anchor="middle" class="d-ts">candidate</text><path d="M320 198 V140 H344" class="d-line" marker-end="url(#f24a)"/><path d="M440 198 V140 H376" class="d-line" marker-end="url(#f24a)"/><line x1="360" y1="124" x2="360" y2="86" class="d-line" marker-end="url(#f24a)"/><circle cx="640" cy="70" r="3.5" class="d-dot"/><rect x="615" y="96" width="50" height="26" rx="8" class="d-box"/><text x="640.0" y="114.0" text-anchor="middle" class="d-t">tanh</text><line x1="640" y1="70" x2="640" y2="94" class="d-line" marker-end="url(#f24a)"/><circle cx="640" cy="160" r="14" class="d-box"/><text x="640" y="165" text-anchor="middle" class="d-t">×</text><line x1="640" y1="124" x2="640" y2="144" class="d-line" marker-end="url(#f24a)"/><rect x="598" y="200" width="84" height="46" rx="8" class="d-box"/><text x="640.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="640.0" y="237.0" text-anchor="middle" class="d-ts">output</text><line x1="640" y1="198" x2="640" y2="176" class="d-line" marker-end="url(#f24a)"/><line x1="656" y1="160" x2="736" y2="160" class="d-line" marker-end="url(#f24a)"/><text x="740" y="150" text-anchor="end" class="d-h">h(t)</text><text x="700" y="182" text-anchor="middle" class="d-ts">read out</text><line x1="20" y1="300" x2="640" y2="300" class="d-line"/><line x1="200" y1="300" x2="200" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="320" y1="300" x2="320" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="440" y1="300" x2="440" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="640" y1="300" x2="640" y2="248" class="d-line" marker-end="url(#f24a)"/><text x="20" y="290" text-anchor="start" class="d-h">h(t-1)</text><text x="350" y="324" text-anchor="middle" class="d-ts">x(t) joins h(t-1): [h(t-1), x(t)] feeds every gate</text><text x="350" y="346" text-anchor="middle" class="d-ts">Gates output numbers between 0 and 1. They act as dimmer switches.</text></svg><div class="figcap">An LSTM cell. The cell state on top is a conveyor belt. Gates decide what is removed, written and read out.</div></div>

<details markdown="block" class="sec" id="lstm-equations">
<summary><span class="t">Equations</span><span class="k">Four weight sets: forget, input, candidate, output.</span></summary>

```
f = σ( W_f · [h(t-1), x(t)] + b_f )      forget gate
i = σ( W_i · [h(t-1), x(t)] + b_i )      input gate
g = tanh( W_g · [h(t-1), x(t)] + b_g )   candidate memory
o = σ( W_o · [h(t-1), x(t)] + b_o )      output gate

c(t) = f ⊙ c(t-1) + i ⊙ g                new memory
h(t) = o ⊙ tanh( c(t) )                  output
```

(⊙ means element by element.)

</details>

<details markdown="block" class="sec" id="lstm-one-step">
<summary><span class="t">One step, with numbers</span><span class="k">0.9 × 1.0 + 0.2 × 0.5 = 1.00, so h = 0.7 × tanh(1.00) = 0.533.</span></summary>

Say the old memory is `c(t-1) = 1.0` and the gates come out as f = 0.9, i = 0.2, o = 0.7, with candidate g = 0.5.

```
c(t) = 0.9 × 1.0 + 0.2 × 0.5 = 1.00
h(t) = 0.7 × tanh(1.00)      = 0.7 × 0.762 = 0.533
```

The cell kept 90% of its old memory and wrote a little of the new candidate.

</details>

<details markdown="block" class="sec" id="lstm-why-it-works">
<summary><span class="t">Why this fixes vanishing gradients</span><span class="k">Along the cell path, the gradient is a product of forget-gate values — learnable, and keepable near 1.</span></summary>

Look at the update: `c(t) = f ⊙ c(t-1) + ...`. The memory is updated by *adding*, and the old memory is carried through, scaled by *f*. The gradient along the cell path is a product of *f* values, not of repeatedly squashed matrix products.

If the forget gate stays near 1, the signal survives. Over 100 steps, `0.99^100 = 0.366`, compared with `0.9^100 = 0.00003` in the chart above. And the network *learns* the gate values, separately for each memory slot and each input.

This additive path is the same idea as a **residual connection** in the [Transformer]({{ '/transformer/' | relative_url }}): `output = x + Sublayer(x)`. The route that makes deep Transformers trainable is the route the LSTM found for long sequences.

</details>

<details markdown="block" class="sec" id="lstm-cost">
<summary><span class="t">What it costs</span><span class="k">About four times a plain RNN layer: 394,240 vs 98,560 parameters (128 inputs, hidden size 256).</span></summary>

Four weight sets instead of one. With 128 inputs and a hidden size of 256, a plain RNN layer has 98,560 parameters and an LSTM layer has 394,240.

</details>

</details>

<details markdown="block" class="sec" id="variants-worth-knowing">
<summary><span class="t">Variants worth knowing</span><span class="k">GRU, stacked and bidirectional are tweaks on the same idea.</span></summary>

<p class="say"><strong>Say it:</strong> Same loop, small changes: fewer gates, more layers, or both directions.</p>

* **GRU** (2014). Two gates instead of three, no separate cell state. About three quarters of the LSTM's parameters, with similar accuracy on many tasks.
* **Stacked RNNs.** Feed one layer's outputs into the next layer, for depth.
* **Bidirectional RNNs.** One pass left-to-right, one right-to-left, then combine. This suits understanding tasks such as tagging, where the whole sentence is available. It cannot be used for generation, because generation has no future to read.

</details>

<details markdown="block" class="sec" id="what-a-trained-rnn-actually-learns">
<summary><span class="t">What a trained RNN actually learns</span><span class="k">Nobody coded the quote detector; training found it.</span></summary>

<p class="say"><strong>Say it:</strong> Tracking structure improves next-character prediction, so hidden units learn it.</p>

None of this structure is hardcoded. Train a character-level LSTM on a big text and it discovers structure nobody labeled: Karpathy's models, trained on Shakespeare, Wikipedia markdown and the Linux source, keep quotes balanced, close brackets in the correct nested order, indent code and close XML tags properly. Individual hidden units become readable - one fires inside quotes, one inside URLs, one counts depth inside a `[[ ... ]]` link. Nobody designed the quote detector; training found that tracking it improved next-character prediction. Samples evolve in a telling order: word boundaries first, then short words, then long words, then themes that span many words (Karpathy, 2015).

Why the state is unavoidable: in "hello", the first `l` is followed by `l`, the second by `o`. The same input needs different answers, so the model cannot decide from the character alone - it must know where it is.

</details>

<details markdown="block" class="sec" id="rnn-lstm-transformer-side-by-side" open>
<summary><span class="t">RNN, LSTM and Transformer side by side</span><span class="k">The Transformer pays for its power with a state that grows.</span></summary>

<p class="say"><strong>Say it:</strong> Direct paths win on recall and parallelism; the bill is a KV cache that grows with length.</p>

| | RNN | LSTM | Transformer |
|---|---|---|---|
| **Path between token 1 and token n** | *n* steps | *n* steps, but gated | 1 step |
| **Training across positions** | Sequential | Sequential | Parallel |
| **What the model remembers** | One small state, overwritten each step | State plus a protected cell | Every earlier token stays visible |
| **Compute per sequence** | Grows with *n* | Grows with *n* | Grows with *n*² |
| **State at inference** | Fixed size | Fixed size | Grows with length (the KV cache) |
| **Long-range recall** | Weak | Better, still limited | Direct, within the context window |

The last two rows are worth a second look. The Transformer paid for its power with a state that grows. **Recurrence is not dead**: newer designs such as state-space models (Mamba) and RWKV revive it, keeping the fixed-size state while making training parallel.

Put a number on it: a Llama-3-8B-class model in FP16 uses about 128 KiB of KV cache per token — roughly 1 GiB at 8,000 tokens — while an RNN's state stays constant at any length.

</details>

<details markdown="block" class="sec" id="connecting-the-dots" open>
<summary><span class="t">Connecting the dots</span><span class="k">Navigation: how this topic links to its neighbours</span></summary>

| Direction | Topic | Link |
|---|---|---|
| → | [Tokenization]({{ '/tokenization/' | relative_url }}) | Each x(t) is one token's embedding. When tokens were characters, sequences were long and every extra step cost an RNN dearly |
| → | [Attention]({{ '/attention/' | relative_url }}) | Attention began as a fix for the one-vector bottleneck (the bottleneck diagram above). Self-attention then replaced the recurrence entirely |
| → | [The Transformer]({{ '/transformer/' | relative_url }}) | The LSTM's additive cell path and the Transformer's residual connections are the same idea. Positional encoding exists because recurrence gave order for free and attention does not. Parallel training removes the sequential limit |
| → | [Agents]({{ '/agents/' | relative_url }}) | An RNN's hidden state is memory that is implicit and fixed in size. Agents make memory explicit and external |
| → | [Ops]({{ '/ops-landscape/' | relative_url }}) | A recurrent model needs constant memory per step. A Transformer's KV cache grows. That difference drives serving cost for long inputs |
| → | [Post-Training]({{ '/post-training/' | relative_url }}) | Chat templates and role markers are special tokens. The tokenizer stays frozen while the model learns to follow them |

</details>

<details markdown="block" class="sec" id="try-it">
<summary><span class="t">Try it</span><span class="k">Run it to see the numbers.</span></summary>

<p class="say"><strong>Say it:</strong> Three short computations: forgetting, repeated multiplication, one LSTM step.</p>

```python
import numpy as np

# 1. A one-number RNN forgets
w_x, w_h = 1.0, 0.5
h = 0.0
for t, x in enumerate([2.0, 0, 0, 0, 0], start=1):
    h = np.tanh(w_x * x + w_h * h)
    print(t, round(h, 4))

# 2. Repeated multiplication
for factor in (0.9, 1.0, 1.1):
    print(factor, [round(factor ** k, 5) for k in (10, 50, 100)])

# 3. One LSTM step with the gates given
c_prev, f, i, g, o = 1.0, 0.9, 0.2, 0.5, 0.7
c = f * c_prev + i * g
h = o * np.tanh(c)
print(round(c, 3), round(h, 3))
```

</details>

<details markdown="block" class="sec" id="check-yourself">
<summary><span class="t">Check yourself</span><span class="k">Six questions — answer aloud before opening each one.</span></summary>

Then answer without looking back: try each one aloud before opening its answer.

**Question 1.** Why does using the *same* weights at every step make vanishing and exploding gradients more likely?

<details class="answer"><summary>Answer</summary><p>The same matrix is applied at every step, so its effect compounds like a matrix raised to a high power. If the repeated factor is below 1 the gradient vanishes; above 1 it explodes. A feed-forward network has different weights in each layer, so its factors vary instead of repeating.</p></details>

**Question 2.** Gradient clipping fixes one of the two problems. Which, and why not the other?

<details class="answer"><summary>Answer</summary><p>Exploding. Clipping caps the gradient's norm, so an oversized update cannot diverge training. Vanishing is the opposite problem: the long-range signal has already been multiplied down to almost nothing, and rescaling a tiny gradient down — which is all clipping does — cannot bring it back.</p></details>

**Question 3.** Why can a Transformer train on all positions at once, while an RNN cannot?

<details class="answer"><summary>Answer</summary><p>In training the whole sequence is fed in together, so attention computes every position in parallel (a causal mask hides the future). An RNN cannot: step <em>t</em> needs <em>h(t-1)</em>, which needs <em>h(t-2)</em>, all the way back.</p></details>

**Question 4.** What does the LSTM's cell update have in common with a residual connection?

<details class="answer"><summary>Answer</summary><p>Both <strong>add</strong> a correction instead of overwriting: <code>c(t) = f ⊙ c(t-1) + i ⊙ g</code> here, <code>output = x + Sublayer(x)</code> in the Transformer. That additive path gives the gradient a direct route — a product of forget-gate values the network can learn to keep near 1, rather than repeatedly squashed matrix products.</p></details>

**Question 5.** In the encoder-decoder setup, what breaks when the source sentence is 100 words long, and what did attention add?

<details class="answer"><summary>Answer</summary><p>The whole source sentence is squeezed into the encoder's single final state — one fixed-size vector whether the sentence has 5 words or 100 — and the decoder must generate from that alone. Attention lets the decoder look back at every encoder state and weight them by relevance, per output step.</p></details>

**Question 6.** Name a situation where a fixed-size recurrent state beats a growing KV cache.

<details class="answer"><summary>Answer</summary><p>Streaming or very long inputs under a tight memory budget: the recurrent state is constant per step, while a KV cache grows with every token (about 128 KiB per token for a Llama-3-8B-class model in FP16 — roughly 1 GiB at 8,000 tokens). The price is recall: the fixed state forgets, the cache does not.</p></details>

</details>

<details markdown="block" class="sec" id="if-they-ask">
<summary><span class="t">If they ask</span><span class="k">Likely follow-ups, in one breath each.</span></summary>

**Why does clipping fix exploding gradients but not vanishing ones?**

<details class="answer"><summary>Answer</summary><p>Clipping rescales an oversized gradient down to a maximum norm, so updates stay bounded and training does not diverge. A vanished gradient is already near zero — clipping passes small gradients through unchanged, and in any case it can only shrink, never restore, a signal that repeated multiplication has already erased.</p></details>

**Why is the forget gate dated 2000, not 1997?**

<details class="answer"><summary>Answer</summary><p>The original 1997 LSTM had input and output gates and a constant-weight cell path: memory, once written, was never erased. Gers, Schmidhuber and Cummins added the learnable forget gate in 2000 (<em>Learning to Forget</em>) so the cell could reset — essential for continual prediction over streams with changing structure.</p></details>

**Why did attention start as an RNN add-on?**

<details class="answer"><summary>Answer</summary><p>Bahdanau et al. (2014) added it to encoder-decoder RNN translation to fix the single-vector bottleneck: the decoder could look back at every encoder state instead of one summary. Three years later the Transformer kept self-attention, added positional encoding to supply the order recurrence gave for free, and dropped the RNN underneath.</p></details>

**When does a fixed-size recurrent state beat a growing KV cache?**

<details class="answer"><summary>Answer</summary><p>When memory or latency per step must stay bounded regardless of length — streaming audio, logs, or very long generation on limited hardware. The cache keeps every token exactly (about 128 KiB per token for a Llama-3-8B-class model in FP16); the recurrent state costs the same at token 10 and token 100,000, but only as a lossy summary.</p></details>

</details>

<details markdown="block" class="sec" id="sources">
<summary><span class="t">Sources</span><span class="k">Primary papers first, then the two blog walkthroughs.</span></summary>

* Sepp Hochreiter and Jürgen Schmidhuber, "Long Short-Term Memory," *Neural Computation* (1997): the original LSTM, with a constant-weight cell path and input/output gates.
* Felix A. Gers, Jürgen Schmidhuber, and Fred Cummins, "Learning to Forget: Continual Prediction with LSTM," *Neural Computation* (2000): adds the forget gate.
* Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014): attention over encoder states, fixing the single-vector bottleneck.
* Ashish Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017): drops recurrence entirely; self-attention plus residual connections.
* Chris Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (2015): the clearest walkthrough of the gates, the conveyor-belt cell state, and why long-term dependencies are hard.
* Andrej Karpathy, [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015): character-level RNNs on real data, and what their hidden units learn.

</details>
