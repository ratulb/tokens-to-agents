---
layout: extra
title: "Diffusion Models: A Primer"
order: 14
description: "The other generative paradigm: learn to reverse a noise process instead of predicting tokens - for images, and for text by masking."
---

# Diffusion Models: A Primer

The long version of the [Diffusion Models]({{ '/diffusion/' | relative_url }}) topic: the math of the noise process, the sampler, the variants, the applications - and the masked version used for language. Nothing here is needed to follow the presentation; it is the derivation shelf behind it.

## The Short Answer

A diffusion model is a generative model that learns to create data by reversing a noise process. A clean image is gradually corrupted with noise until it becomes pure static, then a neural network is trained to undo that process step by step. To generate a new image, generation starts from pure noise and the network denoises it, one step at a time, until a coherent image emerges. For text, the same idea runs with masking instead of noise: tokens are replaced by a mask, and the network learns to restore them.

The core intuition: it is easier to learn how to remove noise than to learn how to generate an image from scratch in one shot. Diffusion breaks the impossible task ("create a photorealistic image") into a thousand easy tasks ("remove a little noise from this almost-image").

## Part 1: The Two Processes

### 1.1 The forward process (fixed, no learning)

The forward process is the corruption step. It is not learned; it is a fixed mathematical schedule.

Starting from a clean image $$x_0$$ (say, a forest), at each timestep $$t = 1, 2, \ldots, T$$ (typically $$T = 1000$$), a small amount of Gaussian noise is added:

$$
x_t = \sqrt{1-\beta_t}\cdot x_{t-1} + \sqrt{\beta_t}\cdot \epsilon
$$

where $$\epsilon \sim \mathcal{N}(0, I)$$ is fresh random noise and $$\beta_t$$ is a small number that increases over time.

What happens:

- At $$t = 0$$: the original clean image.
- At $$t = 500$$: a noisy, recognizable mess.
- At $$t = 1000$$: pure Gaussian noise, with no trace of the original image remaining.

A useful property is that any $$x_t$$ can be sampled directly, without iterating: with $$\alpha_t = 1-\beta_t$$ and $$\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$$,

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\, x_0,\; (1-\bar{\alpha}_t) I\right)
$$

so $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon$$. This closed form is what makes training cheap: a random timestep and a random noise sample give a valid training pair in one line.

The forward process is fixed. No neural network is involved, just a predetermined schedule of adding noise.

### 1.2 The reverse process (learned)

The reverse process is the denoising step. A neural network learns to predict and remove the noise that was added at each timestep.

The network's job: given a noisy image $$x_t$$ and the timestep $$t$$, predict the noise $$\epsilon$$ that was added, or equivalently predict the clean image $$x_0$$ or the mean of the reverse distribution. If the network predicts $$\epsilon_\theta(x_t, t)$$, the reverse mean is:

$$
\mu_\theta(x_t, t)
= \frac{1}{\sqrt{\alpha_t}}
\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\epsilon_\theta(x_t, t)\right)
$$

Training: take a clean image, add a known amount of noise to it using the forward process, and train the network to predict that exact noise. The loss is the difference between the predicted noise and the actual noise added.

Generation: start with pure Gaussian noise $$x_T$$. Run the network to predict the noise, subtract it, and obtain a slightly cleaner $$x_{T-1}$$. Repeat 1000 times. The end result is a novel image $$x_0$$.

The key insight: the network never sees the "big picture" of generating an image. It only learns the local task of removing noise from a noisy image. Composing 1000 of these small denoising steps produces coherent, high-fidelity images.

### 1.3 The training loop in full

The DDPM training procedure, in pseudocode:

```text
repeat:
    x0 ~ q(data)                       # a clean example
    t  ~ Uniform({1, ..., T})           # a random corruption level
    ε  ~ N(0, I)                       # fresh noise
    x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε      # jump straight to timestep t
    take a gradient step on  ‖ε - ε_θ(x_t, t)‖²
```

The simplified objective is:

$$
L_{\text{simple}}(\theta)
= \mathbb{E}_{t,\, x_0,\, \epsilon}
\left[\left\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar{\alpha}_t}\, x_0
+ \sqrt{1-\bar{\alpha}_t}\,\epsilon,\; t\right)\right\|^2\right]
$$

It is a reweighted variational bound on the negative log-likelihood, and the reweighting is deliberate: it down-weights the easy, low-noise steps so training concentrates on the harder, high-noise denoising.

### 1.4 The schedule, by the numbers

With the DDPM schedule (per-step noise growing linearly from 0.0001 to 0.02 over $$T = 1000$$ steps):

| Step *t* | ᾱ | Signal share √ᾱ | Noise share √(1 − ᾱ) |
|---|---|---|---|
| 1 | 0.9999 | 0.9999 | 0.010 |
| 100 | 0.897 | 0.947 | 0.321 |
| 250 | 0.524 | 0.724 | 0.690 |
| 500 | 0.079 | 0.280 | 0.960 |
| 750 | 0.0034 | 0.058 | 0.998 |
| 1000 | 0.00004 | 0.006 | 1.000 |

<div class="fig"><svg viewBox="0 0 830 330" role="img" aria-label="Signal and noise fractions across the 1000-step noise schedule"><line x1="80" y1="260.0" x2="640" y2="260.0" class="d-axis"/><text x="70" y="264" text-anchor="end" class="d-ts">0</text><line x1="80" y1="205.0" x2="640" y2="205.0" class="d-axis"/><text x="70" y="209.0" text-anchor="end" class="d-ts">0.25</text><line x1="80" y1="150.0" x2="640" y2="150.0" class="d-axis"/><text x="70" y="154.0" text-anchor="end" class="d-ts">0.5</text><line x1="80" y1="95.0" x2="640" y2="95.0" class="d-axis"/><text x="70" y="99.0" text-anchor="end" class="d-ts">0.75</text><line x1="80" y1="40.0" x2="640" y2="40.0" class="d-axis"/><text x="70" y="44.0" text-anchor="end" class="d-ts">1</text><text x="80.0" y="280" text-anchor="middle" class="d-ts">0</text><text x="220.0" y="280" text-anchor="middle" class="d-ts">250</text><text x="360.0" y="280" text-anchor="middle" class="d-ts">500</text><text x="500.0" y="280" text-anchor="middle" class="d-ts">750</text><text x="640.0" y="280" text-anchor="middle" class="d-ts">1000</text><text x="360.0" y="302" text-anchor="middle" class="d-t">step t of the forward process (T = 1000)</text><polyline points="80.6,40.0 83.4,40.1 86.2,40.2 89.0,40.4 91.8,40.7 94.6,41.0 97.4,41.4 100.2,41.8 103.0,42.2 105.8,42.8 108.6,43.3 111.4,44.0 114.2,44.6 117.0,45.4 119.8,46.1 122.6,47.0 125.4,47.9 128.2,48.8 131.0,49.8 133.8,50.8 136.6,51.9 139.4,53.0 142.2,54.1 145.0,55.3 147.8,56.6 150.6,57.9 153.4,59.2 156.2,60.6 159.0,62.0 161.8,63.5 164.6,65.0 167.4,66.5 170.2,68.1 173.0,69.7 175.8,71.3 178.6,73.0 181.4,74.7 184.2,76.4 187.0,78.2 189.8,80.0 192.6,81.8 195.4,83.6 198.2,85.5 201.0,87.4 203.8,89.3 206.6,91.2 209.4,93.2 212.2,95.1 215.0,97.1 217.8,99.1 220.6,101.1 223.4,103.2 226.2,105.2 229.0,107.3 231.8,109.3 234.6,111.4 237.4,113.5 240.2,115.6 243.0,117.7 245.8,119.8 248.6,121.9 251.4,124.0 254.2,126.1 257.0,128.2 259.8,130.3 262.6,132.5 265.4,134.6 268.2,136.7 271.0,138.8 273.8,140.8 276.6,142.9 279.4,145.0 282.2,147.1 285.0,149.1 287.8,151.2 290.6,153.2 293.4,155.2 296.2,157.3 299.0,159.3 301.8,161.2 304.6,163.2 307.4,165.2 310.2,167.1 313.0,169.0 315.8,170.9 318.6,172.8 321.4,174.7 324.2,176.5 327.0,178.4 329.8,180.2 332.6,182.0 335.4,183.7 338.2,185.5 341.0,187.2 343.8,188.9 346.6,190.6 349.4,192.2 352.2,193.9 355.0,195.5 357.8,197.1 360.6,198.6 363.4,200.2 366.2,201.7 369.0,203.2 371.8,204.7 374.6,206.1 377.4,207.5 380.2,208.9 383.0,210.3 385.8,211.6 388.6,213.0 391.4,214.2 394.2,215.5 397.0,216.8 399.8,218.0 402.6,219.2 405.4,220.4 408.2,221.5 411.0,222.6 413.8,223.7 416.6,224.8 419.4,225.9 422.2,226.9 425.0,227.9 427.8,228.9 430.6,229.9 433.4,230.8 436.2,231.7 439.0,232.6 441.8,233.5 444.6,234.4 447.4,235.2 450.2,236.0 453.0,236.8 455.8,237.6 458.6,238.3 461.4,239.0 464.2,239.7 467.0,240.4 469.8,241.1 472.6,241.8 475.4,242.4 478.2,243.0 481.0,243.6 483.8,244.2 486.6,244.8 489.4,245.3 492.2,245.9 495.0,246.4 497.8,246.9 500.6,247.4 503.4,247.8 506.2,248.3 509.0,248.7 511.8,249.2 514.6,249.6 517.4,250.0 520.2,250.4 523.0,250.7 525.8,251.1 528.6,251.5 531.4,251.8 534.2,252.1 537.0,252.4 539.8,252.7 542.6,253.0 545.4,253.3 548.2,253.6 551.0,253.9 553.8,254.1 556.6,254.4 559.4,254.6 562.2,254.8 565.0,255.1 567.8,255.3 570.6,255.5 573.4,255.7 576.2,255.9 579.0,256.0 581.8,256.2 584.6,256.4 587.4,256.5 590.2,256.7 593.0,256.8 595.8,257.0 598.6,257.1 601.4,257.3 604.2,257.4 607.0,257.5 609.8,257.6 612.6,257.7 615.4,257.8 618.2,257.9 621.0,258.0 623.8,258.1 626.6,258.2 629.4,258.3 632.2,258.4 635.0,258.5 637.8,258.5" class="d-curve"/><polyline points="80.6,257.8 83.4,253.4 86.2,249.7 89.0,246.1 91.8,242.6 94.6,239.1 97.4,235.6 100.2,232.2 103.0,228.7 105.8,225.3 108.6,221.9 111.4,218.5 114.2,215.1 117.0,211.7 119.8,208.4 122.6,205.1 125.4,201.8 128.2,198.5 131.0,195.2 133.8,192.0 136.6,188.8 139.4,185.6 142.2,182.4 145.0,179.3 147.8,176.2 150.6,173.1 153.4,170.1 156.2,167.0 159.0,164.1 161.8,161.1 164.6,158.2 167.4,155.3 170.2,152.5 173.0,149.7 175.8,146.9 178.6,144.2 181.4,141.4 184.2,138.8 187.0,136.2 189.8,133.6 192.6,131.0 195.4,128.5 198.2,126.1 201.0,123.6 203.8,121.2 206.6,118.9 209.4,116.6 212.2,114.3 215.0,112.1 217.8,109.9 220.6,107.8 223.4,105.7 226.2,103.7 229.0,101.6 231.8,99.7 234.6,97.8 237.4,95.9 240.2,94.0 243.0,92.2 245.8,90.5 248.6,88.7 251.4,87.1 254.2,85.4 257.0,83.8 259.8,82.3 262.6,80.7 265.4,79.3 268.2,77.8 271.0,76.4 273.8,75.1 276.6,73.7 279.4,72.4 282.2,71.2 285.0,70.0 287.8,68.8 290.6,67.7 293.4,66.5 296.2,65.5 299.0,64.4 301.8,63.4 304.6,62.4 307.4,61.5 310.2,60.6 313.0,59.7 315.8,58.8 318.6,58.0 321.4,57.2 324.2,56.4 327.0,55.7 329.8,55.0 332.6,54.3 335.4,53.6 338.2,53.0 341.0,52.4 343.8,51.8 346.6,51.2 349.4,50.7 352.2,50.2 355.0,49.7 357.8,49.2 360.6,48.7 363.4,48.3 366.2,47.9 369.0,47.5 371.8,47.1 374.6,46.7 377.4,46.4 380.2,46.0 383.0,45.7 385.8,45.4 388.6,45.1 391.4,44.8 394.2,44.5 397.0,44.3 399.8,44.0 402.6,43.8 405.4,43.6 408.2,43.4 411.0,43.2 413.8,43.0 416.6,42.8 419.4,42.7 422.2,42.5 425.0,42.4 427.8,42.2 430.6,42.1 433.4,41.9 436.2,41.8 439.0,41.7 441.8,41.6 444.6,41.5 447.4,41.4 450.2,41.3 453.0,41.2 455.8,41.1 458.6,41.1 461.4,41.0 464.2,40.9 467.0,40.9 469.8,40.8 472.6,40.8 475.4,40.7 478.2,40.7 481.0,40.6 483.8,40.6 486.6,40.5 489.4,40.5 492.2,40.5 495.0,40.4 497.8,40.4 500.6,40.4 503.4,40.3 506.2,40.3 509.0,40.3 511.8,40.3 514.6,40.2 517.4,40.2 520.2,40.2 523.0,40.2 525.8,40.2 528.6,40.2 531.4,40.2 534.2,40.1 537.0,40.1 539.8,40.1 542.6,40.1 545.4,40.1 548.2,40.1 551.0,40.1 553.8,40.1 556.6,40.1 559.4,40.1 562.2,40.1 565.0,40.1 567.8,40.1 570.6,40.0 573.4,40.0 576.2,40.0 579.0,40.0 581.8,40.0 584.6,40.0 587.4,40.0 590.2,40.0 593.0,40.0 595.8,40.0 598.6,40.0 601.4,40.0 604.2,40.0 607.0,40.0 609.8,40.0 612.6,40.0 615.4,40.0 618.2,40.0 621.0,40.0 623.8,40.0 626.6,40.0 629.4,40.0 632.2,40.0 635.0,40.0 637.8,40.0" class="d-warn"/><text x="650" y="262.6023800207346" text-anchor="start" class="d-t">signal share √ᾱ</text><text x="650" y="44.0044394575346" text-anchor="start" class="d-t">noise share √(1-ᾱ)</text><text x="10" y="24" text-anchor="start" class="d-h">x_t = √ᾱ · x_0 + √(1-ᾱ) · noise</text></svg><div class="figcap">The noise schedule. The share of the original signal falls from 1 to almost 0 over 1,000 steps. ᾱ is the share of signal variance left.</div></div>

Read the table as a budget: by step 500, most of the signal is gone and the network is working mostly on noise. That is why the loss reweighting above matters.

### 1.5 Worked example: one pixel

Take *x₀* = 0.8 and noise ε = −0.5, at a step where ᾱ = 0.5:

```
x_t = √0.5 × 0.8 + √0.5 × (−0.5) = 0.707 × 0.3 = 0.212
```

The pixel's value 0.8 has been pulled towards 0.2 by the noise.

Now the training loss. The true noise was −0.5, and suppose the network guesses ε̂ = −0.3:

```
loss = (−0.5 − (−0.3))² = 0.04
```

Why predicting noise helps: knowing the noise tells you the clean value. Rearranging the forward formula gives x̂₀ = (x_t − √(1−ᾱ) · ε̂) / √ᾱ.

```
perfect guess  ε̂ = −0.5  ->  x̂₀ = (0.212 + 0.354) / 0.707 = 0.8   (exact)
guess          ε̂ = −0.3  ->  x̂₀ = (0.212 + 0.212) / 0.707 = 0.6   (off by 0.2)
```

## Part 2: Why This Works

### 2.1 The difficulty decomposition

Generating a photorealistic image from scratch is an extremely hard problem. The space of possible images is vast, and the model must simultaneously get every pixel right: texture, lighting, geometry, semantics.

Diffusion decomposes this into many easy problems. At timestep $$t = 999$$, the image is almost pure noise, so the network only needs to make it slightly less noisy, a tiny local adjustment. At $$t = 500$$, the image is half-formed and the network removes a bit more noise. At $$t = 10$$, the image is almost clean and the network makes final refinements.

Each step is easy. The composition of many easy steps is powerful. This is why diffusion training is stable, unlike GANs, which must simultaneously train two competing networks, and why diffusion produces high-fidelity outputs.

### 2.2 The score-based interpretation

A deeper mathematical view: diffusion models learn the score function, the gradient of the log probability of the data. The score points "uphill" toward more likely data. Denoising is equivalent to following the score, moving from noise toward the data manifold. The predicted noise is proportional to the negative score, so a noise-prediction network is implicitly a score network. This connection to score matching is why diffusion models are also called score-based models.

## Part 3: Sampling from Noise to Data

### 3.1 The reverse loop

To generate, run the learned reverse process:

```
x_T  ~  pure noise
for t = T, T-1, ..., 1:
    ε̂  = network(x_t, t)
    x_{t-1} = (1/√α_t) · ( x_t − (β_t / √(1−ᾱ_t)) · ε̂ )  +  σ_t · z
```

Here α_t = 1 − β_t, and *z* is fresh random noise, left out on the last step. Read it as: subtract the noise the network predicts, then add back a small amount of new noise.

Why add noise back? It keeps the process a proper random walk, so different starting noise gives different, varied results. Variants such as DDIM drop the fresh noise. The same seed then always gives the same image, and you can skip steps.

### 3.2 DDIM: fewer steps

The DDPM objective depends only on the marginal distributions $$q(x_t \mid x_0)$$, not on the particular Markov chain that produced them. DDIM exploits this: it defines a family of non-Markovian forward processes with the same marginals and a corresponding family of samplers. The stochasticity is a free parameter. Setting it to zero gives a deterministic, non-Markovian process that can skip steps.

Generation can use 20–50 steps instead of 1000 with minimal quality loss, a 10–50× speedup, and the model does not need retraining.

### 3.3 A working sampler

The sampler below uses data that are exactly +1 or −1, half each. For data this simple, the best possible noise predictor has a closed form, so no training is needed. In a real model, a neural network learns that function from examples. Everything else is the real reverse process from above.

```python
import numpy as np

# 1. The noise schedule and the forward process
T = 1000
beta = np.linspace(1e-4, 0.02, T)
abar = np.cumprod(1 - beta)
for t in (1, 250, 500, 1000):
    print(t, round(abar[t - 1], 4), round(np.sqrt(abar[t - 1]), 3),
          round(np.sqrt(1 - abar[t - 1]), 3))

x0, eps, a = 0.8, -0.5, 0.5
print(round(np.sqrt(a) * x0 + np.sqrt(1 - a) * eps, 3))      # 0.212

# 2. A working sampler with a perfect denoiser
rng = np.random.default_rng(0)
T = 100
beta = np.linspace(1e-4, 0.06, T)
alpha = 1 - beta
abar = np.cumprod(alpha)

def predict_noise(x, t):
    a = abar[t]
    x0_hat = np.tanh(np.sqrt(a) * x / (1 - a))    # best guess of the clean value
    return (x - np.sqrt(a) * x0_hat) / np.sqrt(1 - a)

x = rng.standard_normal(20000)                    # start from pure noise
for t in range(T - 1, -1, -1):
    z = rng.standard_normal(x.shape) if t > 0 else 0
    x = ((x - beta[t] / np.sqrt(1 - abar[t]) * predict_noise(x, t))
         / np.sqrt(alpha[t]) + np.sqrt(beta[t]) * z)

print("share positive:", round((x > 0).mean(), 3))
print("mean |x|:", round(np.abs(x).mean(), 3))
```

Every sample lands on +1 or −1, split about half and half, though the input was a bell curve of noise. Make `predict_noise` return zeros and the samples spread into a wide bell curve instead: the denoiser is what does the work.

## Part 4: What the Network Is

- **Input:** the noisy sample *x_t*, the step *t* (so the network knows how noisy it is), and optionally a text prompt.
- **Output:** the same shape as the input, a prediction of the noise.

Two main designs:

| | U-Net | Diffusion Transformer (DiT) |
|---|---|---|
| **Shape** | Convolutional encoder and decoder. Shrinks the image, then expands it, with skip connections between matching levels. Attention at low resolutions | The image is cut into **patches**. Each patch becomes a token. Ordinary [Transformer]({{ '/transformer/' | relative_url }}) blocks process them |
| **Used by** | DDPM, Stable Diffusion 1.x and 2.x | Stable Diffusion 3, FLUX.1, and video generators such as Sora |
| **Condition on step and prompt** | Injected into blocks | Injected into every block. Text can also join the same attention layer as image tokens |

Transformer denoisers have replaced U-Nets in most large image and video generators. They scale well: FLUX.1 has about 12 billion parameters.

**Tokens and the n² cost return.** A 64×64 latent cut into 2×2 patches gives 32 × 32 = 1,024 tokens. [Self-attention]({{ '/attention/' | relative_url }}) then scores 1,024² ≈ 1 million pairs per head per layer. Double the resolution and you get 4,096 tokens, and the grid grows 16 times.

**How the prompt gets in.** A text encoder (itself a [Transformer]({{ '/transformer/' | relative_url }})) turns the prompt into a sequence of embeddings. The denoiser then uses **[cross-attention]({{ '/attention/' | relative_url }})**: the queries come from the image, and the keys and values come from the text. Each image region can look up the words that matter to it.

## Part 5: Latent Diffusion

Pixels are expensive. A 512×512 colour image has 512 × 512 × 3 = **786,432** numbers.

**Latent diffusion** compresses first. A **VAE** (variational autoencoder) is trained to squeeze an image into a small *latent*: its encoder cuts each side by 8, giving 64 × 64 × 4 = **16,384** numbers. That is **48 times fewer**. Diffusion then runs entirely on latents. Only at the end does the VAE's decoder turn the finished latent back into pixels.

The VAE plays the role that the tokenizer played in [Tokenization]({{ '/tokenization/' | relative_url }}). It is trained first, then frozen. Everything downstream works on its output. And as with tokenizers, it sets limits on what can be drawn: fine detail the VAE cannot represent, the denoiser cannot draw.

The autoencoder is trained with a combination of perceptual and adversarial losses so that reconstructions stay on the image manifold and do not become blurry. Text conditioning enters through cross-attention layers in the denoising backbone, with the prompt encoded by a separate text encoder. This is the architecture behind Stable Diffusion and its successors (SDXL, SD 3.x).

## Part 6: Classifier-Free Guidance

A text-conditioned model can follow a prompt loosely. **Classifier-free guidance (CFG)** tightens it.

- **Training.** Randomly hide the prompt for a fraction of examples. One network learns both the *conditional* and the *unconditional* prediction.
- **Sampling.** At every step, run both. Then **extrapolate** from the unconditional prediction towards the conditional one:

```
ε̂ = ε_uncond + w · (ε_cond − ε_uncond)
```

**Worked example.** Say ε_uncond = 0.10 and ε_cond = 0.30. With *w* = 1 you get the plain conditional answer, 0.30. With a guidance weight of *w* = 7.5:

```
ε̂ = 0.10 + 7.5 × (0.30 − 0.10) = 1.60
```

The step is pushed much harder in the direction the prompt implies. A higher weight means closer prompt-following and less variety. Pushed too far, images look oversaturated and artificial. The price is **two network passes per step**.

Other ways to steer:

- **Image-to-image.** Start from a partly noised input image instead of pure noise. How far you noise it sets how much changes.
- **Inpainting.** Re-noise only a masked region, then denoise it while the rest stays fixed.
- **Extra conditions.** Add control signals such as edges, depth or pose, through add-on modules.

## Part 7: Flow Matching and Fewer Steps

The cost problem is that 50 to 1,000 sequential passes per sample is slow. Three families of fix:

- **Better samplers.** Solvers such as DDIM reach good quality in perhaps 20 to 50 steps instead of 1,000.
- **Distillation.** Train a student model to match a many-step teacher in 1 to 4 steps. Consistency models and "turbo" or "schnell" variants of popular models work this way.
- **Flow matching (rectified flow).** Change what is learned. Stable Diffusion 3 and FLUX.1 are trained this way.

Flow matching trains continuous normalizing flows without simulating the ODE: it regresses the vector field of a fixed conditional probability path instead. The generative model is an ODE:

$$
\frac{dx}{dt} = v_\theta(x, t), \qquad t \in [0, 1]
$$

For the simplest straight path, $$x_t = (1-t)\,x_0 + t\,x_1$$ with $$x_0 \sim \text{noise}$$ and $$x_1 \sim \text{data}$$, the target velocity is just $$x_1 - x_0$$, and training regresses:

$$
L_{\text{FM}}(\theta)
= \mathbb{E}_{t,\, x_0,\, x_1}
\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|^2\right]
$$

The framework covers a family of Gaussian paths that includes diffusion as a special case, and optimal-transport paths are straighter, which means faster training, faster sampling and better generalization.

**In one example.** Using *x₀* = 0.8, ε = −0.5, at the halfway point *t* = 0.5:

```
x_t = (1 − t) · x_0 + t · ε = 0.5 × 0.8 + 0.5 × (−0.5) = 0.15
target velocity v = ε − x_0 = −0.5 − 0.8 = −1.3
```

If the network predicts *v* perfectly, one big step lands exactly on the data:

```
x_0 = x_t − t · v = 0.15 − 0.5 × (−1.3) = 0.8
```

Straight paths tolerate big steps, which is why few-step sampling works well here. (Papers differ on which direction *t* runs, so check the convention before comparing formulas.) Diffusion and flow matching are close relatives: both learn how to move noise to data.

The evidence: in MRI-to-CT synthesis, flow matching (MOTFM) achieved the best overall quality 73× faster than DDPM; in molecular generation, it delivered better convergence and higher-quality 3D poses with fewer computational steps; in protein backbone generation, it achieved ~2× higher designability with 5× fewer sampling steps.

## Part 8: Cost, Counting Passes

The cost of one image is roughly **steps × passes per step × cost per pass**. With 50 steps and CFG (two passes per step), that is 100 network passes.

Compare with [Transformer]({{ '/transformer/' | relative_url }}) and [Ops]({{ '/ops-landscape/' | relative_url }}). A 300-token reply is 300 passes. But the passes are not alike:

- An LLM pass handles **one new token**, and reuses the KV cache for the past.
- A diffusion pass handles **every patch**, every time. Its input changes at each step, so there is no simple cache.

Video adds time as a third dimension. The token count, and therefore [Attention]({{ '/attention/' | relative_url }})'s quadratic cost, grows with it.

## Part 9: Cutting the Attention Bill

The `n²` in [Attention]({{ '/attention/' | relative_url }})'s cost is paid on every pass. For video, and for high-resolution images, that is the dominant bill: a few seconds of video is hundreds of thousands of patches, each attending to all others, at every denoising step. A body of recent work attacks exactly that term. The recurring finding is that **diffusion attention is very sparse and very structured**: most of each query's weight lands on a small set of key blocks, and which blocks depends on the head and barely changes between steps.

- **Exploit sparsity without retraining.** Find the heavy blocks cheaply and compute attention only there. In video DiTs, heads split into *spatial* ones (looking within a frame) and *temporal* ones (looking across frames), so each head gets the pattern it actually uses. Sparse VideoGen does this and reports about 2.3× end-to-end speedup on video models with unchanged quality. The risk is the mismatch: the pattern is chosen after training, so at high sparsity the model is evaluated in a regime it never learned.
- **Train the sparsity in.** The same idea, learned end to end. VSA trains the sparse pattern with the model and cuts training FLOPs by about 2.5× with no change in diffusion loss - the model adapts to the sparse view instead of being squeezed into it afterwards.
- **Mix sparse with linear attention.** Attention weights are not uniformly important: a few are large and full-rank, most are small and nearly low-rank. Sparse-linear attention (SLA) computes the critical ones exactly at `O(n²)`, the marginal ones with linear attention at `O(n)`, and skips the negligible ones. After brief fine-tuning it reports about 20× less attention computation and roughly 2× end-to-end speedup on video generation.
- **Select hierarchically.** Instead of one coarse top-K over blocks, run the selection coarse-to-fine, reusing the indices from one level at the next. This makes both the selection and the attention log-linear rather than quadratic, with large attention speedups at very long sequence lengths.

Two rules of thumb fall out of the papers. Early denoising steps need full attention - that is where the structure is decided - and later steps can reuse a mask computed once. And the sparsity is largely a property of the head and the layer, with only minor variation across inputs, so patterns can be profiled once and reused.

The text side has its own version of this. In masked diffusion, many positions stay fixed from step to step, so a KV cache *does* help, and combining it with parallel decoding (putting several confident tokens per pass) has been the main practical acceleration for diffusion language models.

## Part 10: Diffusion for Language

### 10.1 Why masking instead of noise

Images live in a continuous space: a pixel is a number, so "add a little noise" is well defined. Text is a sequence of discrete tokens. There is no meaningful "slightly noised" version of the word `cat` - the token either is `cat` or is something else.

Discrete diffusion solves this by choosing a corruption that makes sense for a finite vocabulary. The standard choice is an **absorbing state**: a special MASK token. At each step, a token is either kept or replaced by MASK, and once masked it stays masked. (The D3PM framework, Austin et al., 2021, is the general formulation; masked or absorbing diffusion is the simplest instance.)

This gives a clean forward process, a clean training target, and - unlike continuous noise - a way for the model to know exactly which positions need predicting.

### 10.2 The forward process

Take a clean sentence and mask an increasing fraction of its tokens.

| Round | Text |
|---|---|
| Start | The cat is sleeping on the sofa |
| Some masking | The [MASK] is [MASK] on the sofa |
| More masking | [MASK] [MASK] is [MASK] on [MASK] |
| Fully masked | [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] |

At the end, nothing of the original remains, exactly as with pure Gaussian noise for images. The schedule is the mask ratio over the rounds.

### 10.3 Training

For each example:

1. Pick a random mask ratio.
2. Replace that many tokens with MASK.
3. Ask the model to predict the original tokens at the masked positions.
4. Score with cross-entropy on those positions only, and update the weights.

Because there is no causal mask, the model sees tokens on both sides of every blank. That is the central architectural difference from a GPT-style model: the training objective is "restore what is missing, given everything else", not "predict the next token, given the past".

This is the same pretraining-scale recipe as an ordinary LLM - the Transformer, the data, the optimizer - with a different corruption and a different loss.

### 10.4 Generation

To generate, reverse the process:

1. Start with a fully masked answer (of some chosen length).
2. Run the model once and get a prediction for every masked position.
3. Keep the most confident predictions; re-mask the rest.
4. Repeat until nothing is masked.

Two knobs matter in practice. How many tokens to commit per round (parallel decoding) trades speed against the risk of committing to a wrong token. Whether to re-mask already-filled positions allows revision, which an autoregressive model can never do.

The output length is decided before generation starts, or predicted by the model. It is one of the genuinely open problems: an autoregressive model gets length for free from the end-of-text token.

### 10.5 What it buys, and what it costs

| Claim | The honest version |
|---|---|
| **Parallel generation** | Many tokens per pass instead of one. Fewer sequential steps *may* mean lower latency, but each pass is a full forward over all positions, and refinement rounds add more. Not automatically faster |
| **Bidirectional context** | Filling a blank uses both sides. Good for editing, infilling, code completion, rewriting, structured output |
| **Global refinement** | Uncertain positions can be revisited. Good for coherence of a whole output |
| **Token consistency** | Weaker. Tokens predicted together do not condition on each other the way left-to-right generation does |
| **Quality** | Similar-size comparisons still find masked diffusion behind autoregressive models on text. The gap is closing, and the area moves fast |
| **Inference efficiency** | Parallel predictions can be expensive and may need correction; a KV cache does help, because many positions stay fixed between rounds |

The difficulty table worth remembering:

| Challenge | Why it is hard |
|---|---|
| Sequential refinement | Diffusion still needs several rounds |
| Token dependencies | Words depend strongly on one another; parallel prediction weakens that |
| Generation length | The model must decide how long the answer is |
| Training | Diffusion objectives and procedures need careful design |
| Quality | Matching mature autoregressive models is difficult |

### 10.6 The models

- **LLaDA** (Large Language Diffusion Models, Nie et al., 2025). An 8B model trained from scratch as a diffusion LM, with the standard pretraining plus SFT recipe. It reports results competitive with LLaMA3 8B on in-context learning and instruction following, and bidirectionality helps on tasks like reversal-poem completion. [In short →]({{ '/extras/paper-gists/' | relative_url }}#nie2025)
- **Mercury** (Inception Labs, 2025). Commercial-scale diffusion LLMs built for speed. Mercury Coder Mini and Small hit 1,109 and 737 tokens per second on H100 GPUs in independent evaluation, up to 10× faster on average than speed-optimized frontier models at comparable quality. [In short →]({{ '/extras/paper-gists/' | relative_url }}#mercury2025)
- **Gemini Diffusion** (Google). A demonstrated diffusion text model. Details are limited.

### 10.7 Autoregressive versus diffusion for language

| | Autoregressive LLM | Diffusion LM |
|---|---|---|
| What happens each step | Write one new token, never revised | Refine the whole output |
| Number of steps | One per token | A fixed number of rounds |
| Training objective | Predict the next token (cross-entropy) | Predict the masked tokens (cross-entropy on masked positions) |
| Attention mask | Causal: the past only | Bidirectional: everything |
| Natural data | Discrete sequences: text, code | Continuous data, or discrete with masking |
| Editing and infilling | Awkward | Natural: re-mask a region and redo it |
| Cost driver | Tokens generated | Rounds × sequence length |
| Caching | KV cache over the past | KV cache over fixed positions between rounds |
| Maturity | The default for text | Research and early products |

The two families are both iterative refinement with repeated network calls. They differ in what is refined and in the order.

### 10.8 A masked-diffusion demo

A model is replaced by a stand-in that already knows the answer, with a fixed confidence per position. The loop is the real one: predict every masked position, commit the confident ones, re-mask the rest.

```python
import random

random.seed(0)
truth = "The sky is blue because of Rayleigh scattering".split()
confidence = [0.2, 0.9, 0.8, 0.4, 0.95, 0.1, 0.85, 0.6]   # fixed stand-in

x = ["[MASK]"] * len(truth)          # start fully masked
rounds = 0
while "[MASK]" in x:
    rounds += 1
    # 1. Predict every masked position in one pass.
    guesses = {i: truth[i] for i in range(len(x)) if x[i] == "[MASK]"}
    # 2. Tentatively fill them all in.
    for i, tok in guesses.items():
        x[i] = tok
    # 3. Re-mask the least confident half (none when one is left).
    ranked = sorted(guesses, key=lambda i: confidence[i])
    for i in ranked[: len(ranked) // 2]:
        x[i] = "[MASK]"
    print(rounds, " ".join(x))

print("final:", " ".join(x), f"({rounds} rounds)")
```

Each round commits about half of what is left, so the whole sentence takes a handful of rounds instead of one pass per token. In a real model the confidence comes from the model's own probabilities, and the guesses would be wrong sometimes.

## Part 11: What Diffusion Is Used For Now (Late 2026)

### 11.1 Image generation (the mature application)

Diffusion is the dominant paradigm for image generation, surpassing GANs and VAEs in quality and diversity. Stable Diffusion, DALL-E, and Midjourney are all diffusion-based, or flow-matching-based, which is a generalization.

### 11.2 Video generation (the active frontier)

Diffusion Transformers (DiTs) with flow matching are the current state of the art for video generation. The field has moved from 2D U-Nets to 3D/pseudo-3D variants to Transformer-based architectures. Training is extremely resource-intensive: Open-Sora 1.2 required 37.8k H100 GPU hours for a 1.1B model generating 97-frame videos.

### 11.3 Scientific discovery (the emerging application)

Diffusion is used for molecule generation, protein design, and drug discovery:

- **Antimicrobial peptides:** a discrete diffusion model (D3PM) generated candidates where 8 of 10 experimentally screened peptides showed antimicrobial activity.
- **Protein backbone generation:** RFdiffusion solved 23 of 25 motif-scaffolding problems under stringent criteria.
- **AlphaFold 3** uses diffusion to generate 3D atomic coordinates for biomolecular structures.

### 11.4 Time series and spatio-temporal data

Diffusion models are applied to forecasting, imputation, and anomaly detection across healthcare, climate, energy, traffic, and audio.

### 11.5 Reinforcement learning + diffusion (the new frontier)

A 2026 survey covers RL-driven diffusion models: using reinforcement learning as a post-training mechanism to refine diffusion models through reward-driven trajectory optimization. The bottlenecks are reward design fragility, the exploration-exploitation trade-off, and training instability under sparse rewards.

## Part 12: The Honest Limitations

1. **Slow inference.** Diffusion requires many sampling steps (20–1000). Flow matching and distillation are reducing this, but it remains slower than single-step generation (GANs, autoregressive).
2. **Training-sampling mismatch.** Models trained on clean data must generate from noise, a distribution shift that can cause artifacts.
3. **Computational cost.** Training large diffusion models is expensive. Video generation is especially costly.
4. **No explicit likelihood.** Unlike autoregressive models, which give exact token probabilities, diffusion models do not provide tractable likelihoods. This makes evaluation and comparison harder.
5. **Control is still imperfect.** While CFG and conditioning mechanisms provide control, precise geometric or structural control remains an open problem.
6. **Language quality.** For text, masked diffusion still trails autoregressive models of similar size, and parallel prediction weakens the dependencies between tokens.
7. **Output length.** A diffusion language model must choose the length of its answer up front or predict it.
8. **Evaluation.** Standard image scores such as FID compare overall statistics, not whether an image matches its prompt. For text, the usual LLM benchmarks apply, but the speed-quality trade-off needs its own measurement.
9. **Data and misuse.** Questions about the rights to training data, and about realistic synthetic media, remain open.

## Check Yourself

The mathematical versions of the checks that the Diffusion topic can no longer ask:

**What does a diffusion network predict, and how is that scored?** The noise that was added (or, in flow matching, a velocity). It is scored by mean squared error, a regression loss - unlike the cross-entropy used for next-token prediction.

**What does classifier-free guidance cost, and what does turning its weight up do?** Two network passes per step, one conditional and one unconditional. A higher weight follows the prompt more closely and reduces variety; too high, and images look oversaturated or artificial.

## The One-Paragraph Summary

A diffusion model learns to generate data by reversing a fixed corruption process. For images, the forward process gradually corrupts a clean image into pure Gaussian noise over $$T$$ steps (typically 1000), and the reverse process, a neural network trained to predict and remove the noise at each step, generates new data by starting from pure noise and denoising iteratively. For text, the corruption is masking: tokens are replaced by a MASK token, and the network learns to restore them, generating by iteratively unmasking. The key insight: decomposing the hard problem of generation into many easy steps makes training stable and outputs high-fidelity. Key variants: DDPM (original, 1000 steps), DDIM (faster sampling), Latent Diffusion (diffuse in compressed latent space, the architecture behind Stable Diffusion), Diffusion Transformers (Transformer backbone replacing U-Net, now standard for images and video), Flow Matching (learns a velocity field, converges faster with fewer steps, the current frontier), and masked diffusion (the text version). Classifier-Free Guidance controls generation by amplifying the difference between conditional and unconditional predictions. Diffusion is now dominant for image generation, the state of the art for video, emerging in scientific discovery (molecules, proteins), time series, and RL-driven refinement, and being actively explored for language. The persistent limitations: slow inference, training-sampling mismatch, computational cost, imperfect structural control, and - for language - quality behind autoregressive models.

## Sources

* Ho, Jain and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) [In short →]({{ '/extras/paper-gists/' | relative_url }}#ho2020)
* Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (2021) [In short →]({{ '/extras/paper-gists/' | relative_url }}#rombach2021)
* Peebles and Xie, [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#peebles2022)
* Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#lipman2022)
* Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#ho2022cfg)
* Nie et al., [Large Language Diffusion Models (LLaDA)](https://arxiv.org/abs/2502.09992) (2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#nie2025)
* Inception Labs, [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298) (2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#mercury2025)
