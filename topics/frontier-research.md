# Frontier AI Research

## Overview

The frontier of AI has moved from unconstrained scaling of dense transformers to a set of more targeted challenges: overcoming physical hardware limits, aligning models reliably with human intent, and extending reasoning capability beyond what training compute alone can purchase. This file covers the mathematical foundations of the techniques that define state-of-the-art systems in 2025–2026. It assumes familiarity with all preceding topics — particularly [transformers](deep-learning.md), [RLHF](reinforcement-learning.md), [information theory](information-theory.md), and [optimization](optimization.md).

---

## Scaling Laws

Before discussing how to go beyond scaling, it is necessary to understand what scaling laws say precisely.

**Chinchilla scaling laws** (Hoffmann et al., 2022): for a fixed compute budget $C \approx 6ND$ (where $N$ is parameters and $D$ is training tokens), the loss follows:

$$L(N, D) \approx E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

where $E$ is irreducible entropy (a property of the data distribution), and $A, B, \alpha, \beta$ are empirically fit constants. The compute-optimal allocation satisfies:

$$N^* \propto C^{0.5}, \qquad D^* \propto C^{0.5}$$

This overturned the prior assumption that large models undertrained on few tokens were optimal. Chinchilla showed that Gopher (280B parameters, 300B tokens) should have been trained at ~70B parameters on ~1.4T tokens for the same compute. The implication: **most large models prior to 2022 were severely undertrained**.

**The emerging data wall:** the Chinchilla-optimal regime requires $D^* \propto C^{0.5}$ tokens. At sufficient scale, this demand exceeds the supply of high-quality human-generated text — motivating synthetic data, code-heavy pretraining, and mathematical corpora. Training models on model-generated outputs risks **model collapse** (Shumailov et al., 2023): iterative self-distillation causes the tails of the data distribution to collapse, converging to generic, low-entropy outputs. Mitigation requires grounding synthetic generators with formal verifiers (compilers, theorem provers, unit tests).

---

## Mixture of Experts (MoE)

The standard dense transformer applies every parameter to every token. **Sparse Mixture of Experts** (SMoE) replaces the feed-forward sublayer with $N$ expert networks, routing each token to only $k \ll N$ of them:

$$F(x) = \sum_{i \in \text{Top-}k(g(x))} g_i(x)\, E_i(x), \qquad g(x) = \text{softmax}(W_g x)$$

```mermaid
graph TD
    Input["Input Token x"] --> Router["Routing Gate g(x) = softmax(Wₘx)"]
    Router -.->|"g₁ ≈ 0.0"| E1["Expert 1 (Inactive)"]
    Router -->|"g₂ = 0.8"| E2["Expert 2 E₂(x)"]
    Router -.->|"g₃ ≈ 0.0"| E3["Expert 3 (Inactive)"]
    Router -->|"g₄ = 0.2"| E4["Expert 4 E₄(x)"]
    E2 --> Output["F(x) = 0.8·E₂(x) + 0.2·E₄(x)"]
    E4 --> Output
```

This **decouples parameter count from active compute (FLOPs)**: a 100B-parameter MoE model activating 12B parameters per token has the inference cost of a 12B dense model while retaining the knowledge capacity of the full 100B. Switch Transformer, Mixtral 8×7B, and GPT-4 (reported) use this architecture.

**Expert collapse** is the central training instability: the router quickly learns to always prefer a small subset of experts, leaving others undertrained. The standard remedy is an **auxiliary load-balancing loss**:

$$L_{\text{aux}} = \alpha \sum_{i=1}^N f_i \cdot P_i$$

where $f_i$ is the fraction of tokens routed to expert $i$ (computed over a batch) and $P_i = \frac{1}{T}\sum_t g_i(x_t)$ is the mean routing probability. Minimizing $\sum_i f_i P_i$ encourages uniform routing without hard constraints.

---

## Quantization

### Post-Training Quantization (PTQ)

The simplest approach projects a weight matrix $W$ into a lower-precision representation using a scale factor $S$ and zero-point $Z$:

$$W_Q = \text{round}\!\left(\frac{W}{S} + Z\right), \qquad W \approx S(W_Q - Z)$$

Matrix multiplies use low-precision weights, reducing memory bandwidth (the primary bottleneck during decoding). **GPTQ** (Frantar et al., 2022) extends this with a second-order update: after quantizing each weight, it compensates remaining weights using the inverse Hessian of the block's output error, achieving near-lossless 4-bit quantization of 175B+ models.

**AWQ** (Lin et al., 2023) observes that activation magnitudes are highly non-uniform — a small fraction of weights are "salient" (their inputs have large activation magnitude). AWQ searches for per-channel scale factors that protect these weights before rounding:

$$\min_s \left\|Q(W \cdot \text{diag}(s))\cdot \text{diag}(s)^{-1} - W\right\|_F$$

### Extreme Sub-2-Bit Quantization (BitNet / 1.58-bit)

The mathematical limit of quantization is ternary weights. In exactly 1.58-bit models, every weight $W_{ij} \in \{-1, 0, 1\}$ (requiring $\log_2 3 \approx 1.58$ bits per weight). This eliminates floating-point multiplication entirely:

$$Y = WX \implies Y_{ij} = \sum_{k:\, W_{ik}=1} X_{kj} - \sum_{k:\, W_{ik}=-1} X_{kj}$$

All operations reduce to addition and subtraction, drastically cutting energy consumption and enabling efficient hardware implementations without FP16 multiply units.

### TurboQuant: KV Cache Compression

In autoregressive decoding, the **KV cache** — storing all past tokens' key ($K$) and value ($V$) vectors — grows $O(n)$ with sequence length, creating severe memory bandwidth bottlenecks at long context.

**TurboQuant** (DeepMind, 2025) safely compresses the 16-bit KV cache to 3-bit without calibration data via a two-stage pipeline:

```mermaid
graph LR
    KV["16-bit KV Cache"] --> PQ["PolarQuant\n(Random Orthogonal Rotation)"]
    PQ -->|"Outliers suppressed"| Q["3-bit Quantization"]
    Q --> QJL["QJL Transform\n(1-bit residual correction)"]
    QJL --> Out["Compressed KV Cache"]
```

1. **PolarQuant:** apply a random orthogonal rotation matrix $R$ to the hidden activation vectors:

   $$\tilde{X} = RX$$

   Outlier features (large activation spikes concentrated in a small number of dimensions) are spread uniformly across all dimensions by the rotation, suppressing the peak values that cause quantization clipping errors.

2. **QJL (Quantized Johnson-Lindenstrauss):** a 1-bit residual error-correction transform applied during the attention dot product:

   $$\text{score}(q, k) \approx q^\top k_Q + \varepsilon_{\text{res}}$$

   This preserves the softmax probability distribution to be statistically equivalent to full-precision attention, achieving 8x faster inference on H100 GPUs with up to a 6x memory footprint reduction.

---

## Efficient Attention

### FlashAttention

The standard attention computation materializes the full $n \times n$ attention matrix $A = \text{softmax}(QK^\top/\sqrt{d_k})$, requiring $O(n^2)$ memory. For long sequences this is the primary bottleneck.

**FlashAttention** (Dao et al., 2022) computes exact attention in $O(n)$ memory via **tiling**: process blocks of $Q$, $K$, $V$ that fit in SRAM, accumulate the output, and track the running softmax normalization without ever materializing the full attention matrix. The result is identical to standard attention (not an approximation) but 2–4× faster and $O(n)$ in memory.

### Grouped Query Attention (GQA)

**Multi-Head Attention (MHA):** each of $h$ heads has its own $Q$, $K$, $V$ projections — the KV cache stores $h$ key and value vectors per token.

**Multi-Query Attention (MQA):** all query heads share a single $K$, $V$ projection — reduces KV cache by factor of $h$, at some quality cost.

**Grouped Query Attention (GQA)** (Ainslie et al., 2023): partition the $h$ query heads into $g$ groups, each sharing one $K$, $V$ projection:

$$\text{KV cache size} = \frac{g}{h} \times \text{MHA cache size}$$

GQA achieves near-MHA quality at near-MQA memory cost. Used in Llama 2/3, Mistral, Gemma.

### Speculative Decoding

Autoregressive decoding generates one token per forward pass — memory-bandwidth bound at small batch sizes. **Speculative decoding** uses a small draft model $M_q$ to generate $\gamma$ candidate tokens cheaply, then verifies all $\gamma$ tokens in a single forward pass of the large target model $M_p$:

- Accept token $x_i$ if $q(x_i) \leq p(x_i)$ (always accept)
- If $q(x_i) > p(x_i)$, accept with probability $p(x_i)/q(x_i)$, reject otherwise

The acceptance criterion guarantees the output distribution is **identical** to sampling from $M_p$ alone. Expected speedup is $\mathbb{E}[\text{accepted tokens}] / 1$, which is $\gamma \cdot \alpha / (1 - \alpha^\gamma)^{-1}$ approximately, where $\alpha$ is the token-level acceptance rate.

---

## Post-Training Alignment

### RLHF Recap

The standard pipeline (see [Reinforcement Learning](reinforcement-learning.md)):
1. Supervised fine-tuning (SFT) on demonstrations
2. Train reward model $R_\phi(x, y)$ via Bradley-Terry on preference pairs
3. Optimize $\pi_\theta$ with PPO under KL penalty vs. $\pi_{\text{SFT}}$

The KL penalty $\beta \cdot \text{KL}(\pi_\theta \| \pi_{\text{SFT}})$ prevents reward hacking. PPO is effective but complex: requires training four models simultaneously (policy, reference policy, reward model, value function), and is sensitive to hyperparameters.

### Direct Preference Optimization (DPO)

**DPO** (Rafailov et al., 2023) eliminates the reward model entirely by observing that the PPO objective has a **closed-form optimal policy**:

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}R(x, y)\right)$$

Rearranging: $R(x, y) = \beta\log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta\log Z(x)$. Substituting into the Bradley-Terry preference model and noting $Z(x)$ cancels, the preference probability between a winning response $y_w$ and losing response $y_l$ becomes:

$$P(y_w \succ y_l \mid x) = \sigma\!\left(\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)$$

The DPO training loss is simply the negative log-likelihood of this:

$$L_{\text{DPO}}(\pi_\theta) = -\mathbb{E}_{(x,\, y_w,\, y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

DPO trains the policy directly on preference pairs — no separate reward model, no PPO, no value function. Requires only two forward passes (policy and reference) per training step. DPO has become the dominant alignment method for open-source models.

### Weight Tying and Parameter Sharing

Beyond reducing parameters via quantization, modern efficient architectures (e.g., Gemma 2) share weights across layers. Instead of $L$ independent weight matrices $\{W_1, \ldots, W_L\}$, alternating layers share the same parameters:

$$W_{l} \equiv W_{l+2} \quad (\text{every other layer shares})$$

This acts as a regularizer, forcing the model to learn representations that can be refined iteratively under the same linear map — analogous to the implicit recurrence of deep equilibrium models. It allows deep architectures with significantly reduced memory footprint.

---

## Inference-Time Compute

### Process Reward Models (PRMs)

Classical **outcome reward models** (ORMs) score only the final answer. For multi-step reasoning (math, code, logic), this provides a sparse signal — the model cannot learn which reasoning steps were good or bad.

**Process Reward Models** (PRMs) assign a dense reward $r_i$ to each intermediate reasoning step $s_i$:

$$R_{\text{total}} = \sum_{i=1}^T \gamma^{T-i}\, r(s_i)$$

During inference, a search algorithm (best-of-N, beam search, or MCTS) explores the reasoning tree and prunes branches with low PRM scores:

```mermaid
graph TD
    Root["Prompt"] --> S1["Step 1"]
    S1 --> S2A["Step 2A\nPRM: 0.1"]
    S1 --> S2B["Step 2B\nPRM: 0.9"]
    S2B --> S3["Step 3"]
    S2A -.->|"Pruned"| X["✗"]
    S3 --> Win["Solution"]
    style S2B stroke:#00aa00,stroke-width:2px
    style S2A stroke:#cc0000,stroke-width:2px
```

The longer the model is allowed to search at inference time, the higher the probability of reaching a correct solution — **test-time compute scaling**. This is the mechanism underlying OpenAI o1/o3 and DeepSeek-R1.

### Best-of-N and Compute-Optimal Inference

For a generator with accuracy $p$ per sample and an independent verifier, sampling $N$ times and taking the best-scored response gives accuracy:

$$P(\text{at least one correct}) = 1 - (1-p)^N$$

This grows rapidly with $N$ for moderate $p$. The key insight: **at inference time, compute can substitute for model capability** — a smaller, cheaper model sampled many times with a strong verifier can match a much larger model sampled once.

---

## Resources

### Key Papers (All Free)

**Scaling Laws**
- Chinchilla — Hoffmann et al., 2022: https://arxiv.org/abs/2203.15556
- Scaling Laws for Neural Language Models — Kaplan et al., 2020: https://arxiv.org/abs/2001.08361

**Mixture of Experts**
- Switch Transformer — Fedus et al., 2021: https://arxiv.org/abs/2101.03961
- Mixtral of Experts — Jiang et al., 2024: https://arxiv.org/abs/2401.04088

**Quantization**
- GPTQ — Frantar et al., 2022: https://arxiv.org/abs/2210.17323
- AWQ — Lin et al., 2023: https://arxiv.org/abs/2306.00978
- BitNet b1.58 — Ma et al., 2024: https://arxiv.org/abs/2402.17764

**Efficient Attention**
- FlashAttention — Dao et al., 2022: https://arxiv.org/abs/2205.14135
- GQA — Ainslie et al., 2023: https://arxiv.org/abs/2305.13245
- Speculative Decoding — Leviathan et al., 2023: https://arxiv.org/abs/2211.17192

**Alignment**
- DPO — Rafailov et al., 2023: https://arxiv.org/abs/2305.18290
- RLHF — Ouyang et al. (InstructGPT), 2022: https://arxiv.org/abs/2203.02155

**Inference-Time Compute**
- Let's Verify Step by Step (PRMs) — Lightman et al., 2023: https://arxiv.org/abs/2305.20050
- Scaling LLM Test-Time Compute — Snell et al., 2024: https://arxiv.org/abs/2408.03314

**Synthetic Data and Model Collapse**
- AI Models Collapse When Trained on AI-Generated Data — Shumailov et al., 2023: https://arxiv.org/abs/2305.17493

### Key Topics to Master (in order)

1. Chinchilla scaling laws — compute-optimal $N$ and $D$, the data wall
2. Mixture of Experts — top-k routing, expert collapse, load-balancing loss
3. Post-training quantization — PTQ, GPTQ second-order correction, AWQ scale search
4. BitNet — ternary weights, elimination of floating-point multiply
5. TurboQuant — PolarQuant rotation, QJL residual correction, KV cache compression
6. FlashAttention — tiling for $O(n)$ memory, exact (not approximate) attention
7. GQA and MQA — KV cache reduction, quality-speed tradeoff
8. Speculative decoding — draft-then-verify, guaranteed output distribution
9. DPO — closed-form optimal policy derivation, why it eliminates the reward model
10. Process Reward Models — step-level dense rewards, test-time search
11. Test-time compute scaling — best-of-N, MCTS, the compute-accuracy tradeoff
12. Model collapse — distribution tail collapse, formal verifier grounding
