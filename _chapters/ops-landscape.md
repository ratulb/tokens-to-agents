---
layout: chapter
title: "The Ops Landscape"
chapter: 10
permalink: /ops-landscape/
deep_dive: /extras/ops-guide/
description: >
  DevOps to AgentOps: drift, serving budgets, traces, cost per success, and evaluation as a release pipeline.
---


### Every earlier topic left a bill

A model on a whiteboard is worth nothing until it runs reliably for real users. **Ops** is the discipline of keeping a system alive after it ships.


* **[Tokenization]({{ '/tokenization/' | relative_url }}):** every request is metered in tokens.
* **[Attention]({{ '/attention/' | relative_url }}):** a longer context costs more than proportionally.
* **[Transformer]({{ '/transformer/' | relative_url }}):** the weights and the KV cache must fit in memory.
* **[Agents]({{ '/agents/' | relative_url }}):** an agent loop can run away, or act when it should not.

This topic is where those bills come due.

### The stack: one problem per layer

<div class="fig"><svg viewBox="0 0 830 350" role="img" aria-label="Five Ops layers as a staircase, each adding a new problem to solve"><defs><marker id="f81a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="205" width="152" height="95" rx="8" class="d-box"/><text x="86.0" y="229" text-anchor="middle" class="d-h">DevOps</text><text x="86.0" y="247" text-anchor="middle" class="d-ts">focus: code</text><text x="86.0" y="271" text-anchor="middle" class="d-ts">adds: CI/CD, tests,</text><text x="86.0" y="287" text-anchor="middle" class="d-ts">rollback</text><rect x="174" y="163" width="152" height="137" rx="8" class="d-box"/><text x="250.0" y="187" text-anchor="middle" class="d-h">DataOps</text><text x="250.0" y="205" text-anchor="middle" class="d-ts">focus: data</text><text x="250.0" y="229" text-anchor="middle" class="d-ts">adds: quality checks,</text><text x="250.0" y="245" text-anchor="middle" class="d-ts">lineage</text><rect x="338" y="121" width="152" height="179" rx="8" class="d-box"/><text x="414.0" y="145" text-anchor="middle" class="d-h">MLOps</text><text x="414.0" y="163" text-anchor="middle" class="d-ts">focus: models</text><text x="414.0" y="187" text-anchor="middle" class="d-ts">adds: retraining, drift</text><text x="414.0" y="203" text-anchor="middle" class="d-ts">checks, registry</text><rect x="502" y="79" width="152" height="221" rx="8" class="d-box"/><text x="578.0" y="103" text-anchor="middle" class="d-h">LLMOps</text><text x="578.0" y="121" text-anchor="middle" class="d-ts">focus: prompts, scale</text><text x="578.0" y="145" text-anchor="middle" class="d-ts">adds: token budgets,</text><text x="578.0" y="161" text-anchor="middle" class="d-ts">evals, guardrails</text><rect x="666" y="37" width="152" height="263" rx="8" class="d-hi"/><text x="742.0" y="61" text-anchor="middle" class="d-h">AgentOps</text><text x="742.0" y="79" text-anchor="middle" class="d-ts">focus: autonomy</text><text x="742.0" y="103" text-anchor="middle" class="d-ts">adds: traces, budgets,</text><text x="742.0" y="119" text-anchor="middle" class="d-ts">approvals</text><line x1="10" y1="322" x2="816" y2="322" class="d-acc" marker-end="url(#f81a)"/><text x="413" y="342" text-anchor="middle" class="d-ts">each layer keeps the needs of the one before and adds a new kind of uncertainty</text></svg><div class="figcap">The Ops layers as a staircase. Each step keeps the needs of the one below and adds a new kind of uncertainty.</div></div>

| Layer | What it manages | The new problem it exists for | What goes wrong without it |
|---|---|---|---|
| **DevOps** | Code | Shipping changes quickly and safely | "Works on my machine". Slow manual releases. No way back |
| **DataOps** | Data pipelines | Bad or late data | An upstream schema change silently corrupts a model |
| **MLOps** | Models | Models decay as the world changes | Accuracy falls for months and nobody notices |
| **LLMOps** | Prompts, fine-tunes, indexes, guardrails | Cost per token, variable output, safety | A prompt tweak doubles the bill or leaks private data |
| **AgentOps** | Whole runs: plans, tool calls, actions | Autonomy. The system picks its own path | An agent loops or acts wrongly while every log line says "200 OK" |

The theme is **increasing uncertainty**. DevOps assumes deterministic code: if the code is correct, the system works. AgentOps assumes a probabilistic system that may take a wrong path. Each layer exists to contain a little more of that uncertainty.

So the question that matters at every layer is the same: *how fast can you detect that something has gone wrong, and correct it?*

**A caution about the labels.** The neat nesting (DevOps inside MLOps inside LLMOps inside AgentOps) is a teaching device. It captures that each layer inherits the previous layer's needs. In practice the terms overlap and vendors use them differently. AgentOps in particular is young: one industry overview describes it as a roughly defined set of emerging practices, and a 2024 research paper frames it as a DevOps paradigm specialized for agents. Use the names as shorthand for the *problems*, not as strict categories.

### DevOps and DataOps: the foundation

**DevOps** treats code as the artifact. Its toolkit:

* **CI/CD:** every change is built, tested and deployed by an automated pipeline.
* **Infrastructure as code:** environments are described in files, so they can be recreated.
* **Observability:** metrics, logs and traces.
* **Rollback:** any release can be undone quickly.

**DataOps** applies the same discipline to data: schema and range checks, freshness alerts, versioned datasets, and **lineage** (knowing where each number came from). In the LLM era, "data" also means the documents behind retrieval ([Agents]({{ '/agents/' | relative_url }})). Stale, duplicated or private text in that index is a DataOps failure.

### MLOps: models decay

Why is this not just DevOps? Because the code can stay identical while behavior changes. Models are shaped by data, and the world's data moves.

MLOps adds experiment tracking, a **model registry** (a versioned catalog of trained models), training pipelines, **continuous training**, and monitoring of the model itself. A well-known 2015 paper, *Hidden technical debt in machine learning systems* (Sculley et al.), made the point that the model code is a small part of a real ML system. The surrounding data pipelines and configuration are where the debt piles up.

<div class="fig"><svg viewBox="0 0 830 320" role="img" aria-label="Illustrative live accuracy decaying over weeks and being reset by retraining"><line x1="70" y1="260.0" x2="700" y2="260.0" class="d-axis"/><text x="60" y="264.0" text-anchor="end" class="d-ts">84%</text><line x1="70" y1="216.0" x2="700" y2="216.0" class="d-axis"/><text x="60" y="220.0" text-anchor="end" class="d-ts">86%</text><line x1="70" y1="172.0" x2="700" y2="172.0" class="d-axis"/><text x="60" y="176.0" text-anchor="end" class="d-ts">88%</text><line x1="70" y1="128.0" x2="700" y2="128.0" class="d-axis"/><text x="60" y="132.0" text-anchor="end" class="d-ts">90%</text><line x1="70" y1="84.0" x2="700" y2="84.0" class="d-axis"/><text x="60" y="88.0" text-anchor="end" class="d-ts">92%</text><line x1="70" y1="40.0" x2="700" y2="40.0" class="d-axis"/><text x="60" y="44.0" text-anchor="end" class="d-ts">94%</text><text x="70.0" y="280" text-anchor="middle" class="d-ts">0</text><text x="227.5" y="280" text-anchor="middle" class="d-ts">5</text><text x="385.0" y="280" text-anchor="middle" class="d-ts">10</text><text x="542.5" y="280" text-anchor="middle" class="d-ts">15</text><text x="700.0" y="280" text-anchor="middle" class="d-ts">20</text><text x="385.0" y="302" text-anchor="middle" class="d-t">weeks in production</text><text x="18" y="150.0" text-anchor="middle" class="d-t" transform="rotate(-90 18 150.0)">live accuracy</text><line x1="70" y1="172.0" x2="700" y2="172.0" class="d-mid"/><text x="710" y="176.0" text-anchor="start" class="d-t">alert threshold</text><polyline points="70.0,84.0 101.5,96.1 133.0,108.2 164.5,120.3 196.0,132.4 227.5,144.5 259.0,156.6 290.5,168.7 322.0,180.8 353.5,84.0 385.0,96.1 416.5,108.2 448.0,120.3 479.5,132.4 511.0,144.5 542.5,156.6 574.0,168.7 605.5,180.8 637.0,84.0 668.5,96.1 700.0,108.2" class="d-curve"/><text x="337.75" y="38.0" text-anchor="middle" class="d-ts">alert, retrain, redeploy</text><text x="621.25" y="38.0" text-anchor="middle" class="d-ts">alert, retrain, redeploy</text><text x="70" y="24" text-anchor="start" class="d-h">Illustrative: accuracy erodes as the world changes. Monitoring catches it. Retraining resets it.</text></svg><div class="figcap">Drift in one picture. Accuracy erodes, an alert fires, retraining resets it. The numbers are illustrative.</div></div>

**Three kinds of drift:**

| Kind | What changes | Example |
|---|---|---|
| **Data drift** | The distribution of inputs | Customers' average transaction size rises |
| **Concept drift** | The relationship between inputs and the right answer | A new fraud tactic makes a familiar-looking transaction fraudulent |
| **Training-serving skew** | Features are computed differently in training and in production | Training used cleaned text. Production sends raw text |

**Worked example: measuring data drift.** A common measure is the **population stability index (PSI)**. Split a feature into bins. Compare the share of traffic in each bin at training time (*expected*) with today (*actual*). For each bin, add (actual − expected) × ln(actual / expected).

| Bin | Expected | Actual | Contribution |
|---|---|---|---|
| 1 | 10% | 5% | 0.035 |
| 2 | 20% | 15% | 0.014 |
| 3 | 40% | 35% | 0.007 |
| 4 | 20% | 25% | 0.011 |
| 5 | 10% | 20% | 0.069 |
| **PSI** | | | **0.136** |

A common rule of thumb treats below 0.1 as stable, 0.1 to 0.25 as a moderate shift, and above 0.25 as a major shift. So 0.136 says: look into it. Note what it does *not* say. Input drift is an **early warning**, not proof that accuracy fell. Labels often arrive late, so drift on inputs is frequently the only signal you have in time.

### LLMOps: tokens, memory and safety

**What changes.** You usually do not train the model. Your artifacts are a *bundle*: the model version, the prompt, the tool definitions, the retrieval index, the guardrail settings, and the tokenizer ([Tokenization]({{ '/tokenization/' | relative_url }})). A change to any of them changes behavior, so **version them together**.

Hosted models are updated and retired by their providers. **Pin the exact model version**, and re-run your tests before you move to a new one.

Three concerns dominate.

**1. Cost.** The bill is roughly input tokens × input price + output tokens × output price. Output tokens are typically priced higher. Repeated prefixes can often be cached at a lower price.

**2. Latency and capacity.** Two separate clocks run in every request.

| | What happens | What limits it |
|---|---|---|
| **Time to first token** | The whole prompt is processed in parallel | Compute. Grows with prompt length |
| **Time per output token** | One token at a time ([Transformer]({{ '/transformer/' | relative_url }})'s generation loop) | Memory bandwidth |

Why memory bandwidth? Each generated token requires reading every weight once. **Worked example.** A 7-billion-parameter model in fp16 is 14 GB of weights. A GPU with about 2 TB/s of memory bandwidth reads that in 14 / 2,000 = 7 ms. So one request tops out near 140 tokens per second, and a 300-token answer takes about 2.1 seconds after the first token. Serving many requests together shares each weight read across all of them, which is why batching raises throughput.

Capacity is the KV cache from the [Transformer]({{ '/transformer/' | relative_url }}). For this model (32 layers, hidden size 4,096), each token needs 2 × 32 × 4,096 × 2 bytes = 524,288 bytes of cache. A 4,096-token request holds about 2.1 GB.

<div class="fig"><svg viewBox="0 0 830 255" role="img" aria-label="GPU memory split between model weights and KV cache for 8, 16 and 30 concurrent requests"><text x="10" y="24" text-anchor="start" class="d-h">One 80 GB GPU serving a 7B model: weights are fixed, the KV cache grows with every request</text><text x="178" y="74" text-anchor="end" class="d-t">8 requests</text><rect x="190" y="52" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="52" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="52" width="111.7" height="34" rx="6" class="d-seg2"/><text x="235.5" y="74" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="336.834574848" y="74" text-anchor="middle" class="d-t">KV cache 17 GB</text><text x="720.0" y="74" text-anchor="start" class="d-t">31 GB</text><text x="178" y="126" text-anchor="end" class="d-t">16 requests</text><rect x="190" y="104" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="104" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="104" width="223.3" height="34" rx="6" class="d-seg2"/><text x="235.5" y="126" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="392.669149696" y="126" text-anchor="middle" class="d-t">KV cache 34 GB</text><text x="720.0" y="126" text-anchor="start" class="d-t">48 GB</text><text x="178" y="178" text-anchor="end" class="d-t">30 requests</text><rect x="190" y="156" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="156" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="156" width="418.8" height="34" rx="6" class="d-seg2"/><text x="235.5" y="178" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="490.37965568000004" y="178" text-anchor="middle" class="d-t">KV cache 64 GB</text><text x="720.0" y="178" text-anchor="start" class="d-t">78 GB</text><text x="10" y="230" text-anchor="start" class="d-ts">Each request holds 4,096 tokens, about 2.1 GB of cache. fp16, 32 layers, hidden size 4,096. Ignores activations and overhead.</text></svg><div class="figcap">Capacity planning for one GPU. The weights cost the same however many users there are. The KV cache from the Transformer does not.</div></div>

On an 80 GB GPU, 14 GB goes to weights. The remaining 66 GB holds about 30 requests of that length. Real systems fit somewhat fewer, because activations and overhead take their share. Techniques that shrink the cache, such as grouped-query attention (sharing keys and values across attention heads) and quantizing the cache, raise the number. Longer contexts lower it. This is [Attention]({{ '/attention/' | relative_url }})'s cost and [Transformer]({{ '/transformer/' | relative_url }})'s memory, turned into a capacity plan.

**3. Quality and safety.** Many LLM outputs have no single correct answer, so evaluation is harder than in classic ML. The toolkit:

* **Golden sets:** fixed inputs with known good outputs or checkable properties.
* **LLM-as-judge:** another model grades the output. It is cheap and scalable, and it has known biases, such as favoring longer answers. Calibrate it against human labels.
* **Human review** of samples.
* **Red-teaming** for jailbreaks and the injection attacks of [Agents]({{ '/agents/' | relative_url }}).
* **Guardrails** at runtime: input and output filters, private-data scrubbing, schema checks on structured output.

### AgentOps: observability for runs, not requests

Ordinary monitoring watches requests. Each model call can look perfectly healthy while the *run* goes wrong: a tool returns stale data and the agent carries on, an early mistake poisons later steps, or the same agent takes 8 steps on one input and 60 on another. None of that shows up as an HTTP error.

So AgentOps records the whole run as a **trace**: a tree of timed steps (called *spans*).

<div class="fig"><svg viewBox="0 0 830 345" role="img" aria-label="One agent run drawn as a trace of nested spans over time"><text x="10" y="24" text-anchor="start" class="d-h">One agent run as a trace (timings are illustrative; the tokens match the Agents example)</text><line x1="250" y1="40" x2="250" y2="288" class="d-axis"/><text x="250" y="306" text-anchor="middle" class="d-ts">0 s</text><line x1="314" y1="40" x2="314" y2="288" class="d-axis"/><text x="314" y="306" text-anchor="middle" class="d-ts">1 s</text><line x1="378" y1="40" x2="378" y2="288" class="d-axis"/><text x="378" y="306" text-anchor="middle" class="d-ts">2 s</text><line x1="442" y1="40" x2="442" y2="288" class="d-axis"/><text x="442" y="306" text-anchor="middle" class="d-ts">3 s</text><line x1="506" y1="40" x2="506" y2="288" class="d-axis"/><text x="506" y="306" text-anchor="middle" class="d-ts">4 s</text><line x1="570" y1="40" x2="570" y2="288" class="d-axis"/><text x="570" y="306" text-anchor="middle" class="d-ts">5 s</text><line x1="634" y1="40" x2="634" y2="288" class="d-axis"/><text x="634" y="306" text-anchor="middle" class="d-ts">6 s</text><line x1="698" y1="40" x2="698" y2="288" class="d-axis"/><text x="698" y="306" text-anchor="middle" class="d-ts">7 s</text><text x="10" y="63" text-anchor="start" class="d-t">invoke_agent</text><rect x="250.0" y="48" width="416.0" height="20" rx="4" class="d-box"/><text x="674.0" y="63" text-anchor="start" class="d-ts">6.5 s in total</text><text x="26" y="93" text-anchor="start" class="d-t">chat</text><rect x="250.0" y="78" width="83.2" height="20" rx="4" class="d-bar"/><text x="341.2" y="93" text-anchor="start" class="d-ts">2,000 in · 40 out</text><text x="26" y="123" text-anchor="start" class="d-t">execute_tool: search</text><rect x="333.2" y="108" width="51.2" height="20" rx="4" class="d-seg2"/><text x="26" y="153" text-anchor="start" class="d-t">chat</text><rect x="384.4" y="138" width="70.4" height="20" rx="4" class="d-bar"/><text x="462.8" y="153" text-anchor="start" class="d-ts">2,500 in · 40 out</text><text x="26" y="183" text-anchor="start" class="d-t">execute_tool: search</text><rect x="454.8" y="168" width="44.8" height="20" rx="4" class="d-seg2"/><text x="26" y="213" text-anchor="start" class="d-t">chat</text><rect x="499.6" y="198" width="76.8" height="20" rx="4" class="d-bar"/><text x="584.4" y="213" text-anchor="start" class="d-ts">3,000 in · 30 out</text><text x="26" y="243" text-anchor="start" class="d-t">execute_tool: subtract</text><rect x="576.4" y="228" width="6.4" height="20" rx="4" class="d-seg2"/><text x="26" y="273" text-anchor="start" class="d-t">chat</text><rect x="582.8" y="258" width="83.2" height="20" rx="4" class="d-bar"/><text x="674.0" y="273" text-anchor="start" class="d-ts">3,500 in · 20 out</text><text x="10" y="332" text-anchor="start" class="d-ts">Span names follow OpenTelemetry's GenAI conventions, which are still marked as in development.</text></svg><div class="figcap">One agent run as a trace. Model calls and tool calls nest under one parent, so you can see where the time and tokens went.</div></div>

OpenTelemetry, the common tracing standard, has conventions for exactly this. An `invoke_agent` span covers one turn. Model calls appear as `chat` spans, and tool runs as `execute_tool` spans, nested inside. Those conventions are still marked as being in *development*, so pin the version you emit and expect changes.

**What to capture.** Every model call (prompt, output, tokens). Every tool call (arguments, result). The sequence of steps. Time per step. Cost per run. Any subagents spawned.

A warning: a trace contains prompts, user data and tool results. **Treat traces as sensitive data.** Decide what to redact and how long to keep them.

**What to watch:**

| Metric | What it tells you | A sign of trouble |
|---|---|---|
| **Task success rate** | Is the agent doing its job? | Drops below its baseline |
| **Steps per task** (median and 95th percentile) | Confusion and loops | The tail grows |
| **Tool error rate** | Broken tools or bad schemas | A spike after a release |
| **Tokens and cost per run** | The economics | Runs exceeding budget |
| **Latency per step and per run** | User experience | The 95th percentile climbs |
| **Step-budget hits** | Runaway loops | Rising count |
| **Approval requests and denials** | Overreach | Unusual patterns |

**Controls, not just dashboards.** The defenses from [Agents]({{ '/agents/' | relative_url }}) live in the harness and run at runtime: a step budget, a spend cap, a tool allowlist, approval gates for risky actions. Observability tells you what happened. Controls limit what *can* happen.

**Worked example: cost per success.** Use the run from [Agents]({{ '/agents/' | relative_url }}): 42,500 input tokens and about 2,000 output tokens. With made-up prices of $3 per million input tokens and $15 per million output tokens:

```
42,500 x $3 / 1M  +  2,000 x $15 / 1M  =  $0.1275 + $0.030  =  $0.1575 per run
```

If only 60% of runs succeed, the cost of one *successful* result is \$0.1575 / 0.6 = **\$0.2625**. Track cost per success, not cost per run. Raising reliability lowers it, just as cutting tokens does.

### Evaluation and release as a pipeline

For an LLM system the **unit of release** is the whole bundle: model, prompt, tools, index and guardrails. Test it, roll it out gradually, and keep a way back.

| Stage | What it does | What it protects against |
|---|---|---|
| **Offline evaluation** | Run a fixed test set before release. Block the release if scores drop | Regressions you can predict |
| **Shadow mode** | The new version sees real traffic, but its outputs are logged, not shown | Surprises from real inputs, with no user impact |
| **Canary** | The new version serves a small slice of users | A large blast radius |
| **A/B test** | Compare two versions on live metrics | Guessing which is better |
| **Rollback** | Revert the entire bundle in one step | A bad release that got through |

Close the loop: **every production failure becomes a test case.** Then the offline suite gets better the longer the system runs.

### Worked example: taking the Agents agent to production

| Layer | What you do |
|---|---|
| **DevOps** | Containerize the harness. Run tool tests in CI. Keep secrets out of prompts. Autoscale. Make rollback one command |
| **DataOps** | Keep the retrieval index fresh, de-duplicated and scrubbed of private data, with lineage back to the source |
| **MLOps** | Pin the model version. Record which version served each run. Re-run the regression suite before any upgrade |
| **LLMOps** | Version prompts. Set token and spend budgets. Cache repeated prefixes. Add guardrails, rate limits and a fallback model |
| **AgentOps** | Trace every run. Set a step budget. Restrict tools to the minimum. Require approval for risky actions. Alert on steps, cost and tool errors |
| **Release** | Offline evaluation, then shadow, then canary, then full. Keep the previous bundle ready to roll back |

An agent's failure is not a bad prediction. It is a bad plan, carried out. This table is how you detect it, bound it and recover from it.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [RNN and LSTM]({{ '/sequence-models/' | relative_url }}) | A recurrent model keeps a fixed-size state, so its memory need per request is constant. A Transformer's KV cache grows, which is what the diagram prices |
| ← | [Tokenization]({{ '/tokenization/' | relative_url }}) | Tokens are the unit of billing. The tokenizer version belongs in the release bundle |
| ← | [Attention]({{ '/attention/' | relative_url }}) | Context length drives both prompt-processing time and cache size |
| ← | [The Transformer]({{ '/transformer/' | relative_url }}) | Weights plus KV cache set capacity. The sequential generation loop sets per-token speed |
| ← | [Diffusion]({{ '/diffusion/' | relative_url }}) | Image generation repeats a network pass for many denoising steps, so its cost scales with the step count in the same way |
| ← | [Agents]({{ '/agents/' | relative_url }}) | Step budgets, traces, evaluation and approval gates are the runtime half of the defenses described there |
| → | [Self-Check Exercises]({{ '/exercises/' | relative_url }}) | A way to test yourself on the whole stack |
| ← | [Post-Training]({{ '/post-training/' | relative_url }}) | Reasoning models spend many more tokens per answer. LoRA adapters belong in the release bundle. A provider's post-training update can change behavior, which is why versions are pinned |

</details>

### Try it, then check yourself

```python
import math, time
from contextlib import contextmanager

# 1. Drift: population stability index
expected = [0.10, 0.20, 0.40, 0.20, 0.10]
actual   = [0.05, 0.15, 0.35, 0.25, 0.20]
psi = sum((a - e) * math.log(a / e) for a, e in zip(actual, expected))
print("PSI", round(psi, 3))

# 2. Serving budget: 7B model, fp16, 32 layers, hidden size 4096
weights_gb = 7e9 * 2 / 1e9
kv_per_token = 2 * 32 * 4096 * 2              # K and V, in bytes
kv_per_request_gb = kv_per_token * 4096 / 1e9
print(weights_gb, round(kv_per_request_gb, 2),
      int((80 - weights_gb) // kv_per_request_gb))

# 3. Cost per success, with made-up prices ($3 and $15 per million tokens)
cost = 42_500 * 3e-6 + 2_000 * 15e-6
print(round(cost, 4), round(cost / 0.6, 4))

# 4. A tiny tracer
spans = []

@contextmanager
def span(name, **attrs):
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = round((time.perf_counter() - start) * 1000, 1)
        spans.append({"name": name, "ms": ms, **attrs})

with span("invoke_agent"):
    with span("chat", tokens_in=2000):
        time.sleep(0.01)
    with span("execute_tool", tool="search"):
        time.sleep(0.005)

for s in spans:
    print(s)        # children finish first; times vary
```

Then answer without looking back:

* Why do request-level logs miss most agent failures? What does a trace add?
* PSI is 0.14. What does that tell you, and what does it not tell you? What would you check first?
* Work out the KV cache per token for a model with 24 layers, hidden size 2,048, in fp16.
* Decoding is limited by memory bandwidth, yet batching raises throughput. Why?
* A run costs $0.16 and succeeds 60% of the time. What does one success cost, and what are two ways to lower it?
* Why must the model, prompt, tools and index be versioned and released together?
* Which release stage shows you real-world behavior without exposing any user to it?

### Sources

* OpenTelemetry, [Semantic conventions for generative AI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/)
* Dong, Lu and Zhu, [AgentOps: Enabling Observability of LLM Agents](https://arxiv.org/abs/2411.05285) (2024)
* Sculley et al., *Hidden technical debt in machine learning systems* (NeurIPS 2015)

