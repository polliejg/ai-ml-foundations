# Frontier AI Research

## Overview

The frontier of AI has moved from naive scaling of dense transformers to a co-designed stack of **architectural efficiency**, **hardware-aware systems**, **scaling-law engineering**, and **verifiable-reward post-training**. This page serves as a high-level synthesis of frontier model architectures, compression, and inference efficiency. For deep mathematical and systems treatments of each pillar, follow the dedicated frontier pages:

- [ML Systems & Hardware](ml-systems-and-hardware.md) — GPU roofline math, CUDA/Triton kernels, FlashAttention internals, FP8/FP4 numerics
- [Distributed Training & Inference](distributed-training-and-inference.md) — 5D parallelism, FSDP/ZeRO, TP/PP/CP/EP, PagedAttention, disaggregated serving
- [Scaling & Training Dynamics](scaling-and-training-dynamics.md) — Chinchilla & inference-optimal scaling, $\mu$P, stability engineering, data curation
- [Post-Training, RLVR & Agents](post-training-and-rlvr.md) — SFT, DPO, GRPO/RLVR, long-CoT reasoning, multi-turn agentic RL
- [Generative & Multimodal Models](generative-and-multimodal.md) — Flow Matching, DiT, native multimodal & VLM architectures
- [Evals, Interpretability & Safety](evals-interpretability-and-safety.md) — Pass@k, statistical eval design, SAEs, superposition, alignment & red-teaming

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
    Input["Input Token x"] --> Router["Routing Gate g(x) = softmax(W_g x)"]
    Router -.->|"g₁ ≈ 0.0"| E1["Expert 1 (Inactive)"]
    Router -->|"g₂ = 0.8"| E2["Expert 2 E₂(x)"]
    Router -.->|"g₃ ≈ 0.0"| E3["Expert 3 (Inactive)"]
    Router -->|"g₄ = 0.2"| E4["Expert 4 E₄(x)"]
    E2 --> Output["F(x) = 0.8·E₂(x) + 0.2·E₄(x)"]
    E4 --> Output
```

This **decouples parameter count from active compute (FLOPs)**: a 671B-parameter MoE activating 37B parameters per token (DeepSeek-V3) has the FLOP cost of a 37B dense model while retaining the capacity of 671B parameters.

**Expert collapse** is the central training instability: the router quickly learns to prefer a small subset of experts, leaving others undertrained and creating severe GPU load imbalance across expert-parallel ranks.

**Classical remedy — Auxiliary load-balancing loss:**

$$L_{\text{aux}} = \alpha N \sum_{i=1}^N f_i \cdot P_i$$

where $f_i$ is the fraction of tokens routed to expert $i$ in the batch and $P_i = \frac{1}{T}\sum_t g_i(x_t)$ is the mean routing probability. Minimizing $\sum_i f_i P_i$ encourages uniform routing.

**Modern Frontier MoE Design (DeepSeek-V3 / Qwen3 / Mixtral evolution):**
- **Fine-grained & shared experts:** split FFNs into many smaller experts (e.g., 256 routed experts, top-8 active) plus 1–2 always-active **shared experts** that capture common knowledge so routed experts can specialize cleanly.
- **Auxiliary-loss-free load balancing:** large $\alpha$ in $L_{\text{aux}}$ degrades language modeling loss by fighting the primary gradient. DeepSeek-V3 instead adds a dynamic per-expert bias $b_i$ *only during top-$k$ selection* ($s'_i = g_i(x) + b_i$), nudging $b_i$ down for overloaded experts and up for underloaded experts without adding an interfering gradient term.
- **Dropless MoE (MegaBlocks):** replaces fixed expert capacity factors (which drop tokens when experts overflow) with block-sparse matrix multiplication so zero tokens are dropped.

---

## Quantization

### Post-Training Quantization (PTQ)

The simplest approach projects a weight matrix $W$ into a lower-precision representation using a scale factor $S$ and zero-point $Z$:

$$W_Q = \text{round}\!\left(\frac{W}{S} + Z\right), \qquad W \approx S(W_Q - Z)$$

Matrix multiplies use low-precision weights, reducing memory bandwidth (the primary bottleneck during decoding). **GPTQ** (Frantar et al., 2022) extends this with a second-order update: after quantizing each weight, it compensates remaining weights using the inverse Hessian of the block's output error, achieving near-lossless 4-bit quantization of 175B+ models.

**AWQ** (Lin et al., 2023) observes that activation magnitudes are highly non-uniform — a small fraction (~1%) of weight channels are "salient" because their corresponding input activations $X$ have large magnitude. AWQ searches for per-channel scale factors $s$ that protect salient weights before quantization by minimizing output activation error:

$$\min_s \left\|Q(W \cdot \text{diag}(s))\cdot \left(\text{diag}(s)^{-1} X\right) - W X\right\|_F$$

Because $\text{diag}(s)^{-1}$ can be fused into the preceding RMSNorm/LayerNorm weights, AWQ adds zero runtime overhead.

### Low-Precision Native Training (FP8 & FP4)

Beyond post-training quantization, frontier models are increasingly **trained natively in FP8** (e.g., DeepSeek-V3) and researched in NVFP4/MXFP4. Fine-grained blockwise/tilewise scaling (e.g., $1\times 128$ activation tiles and $128\times 128$ weight blocks) isolates activation outliers while accumulating matmuls in FP32 to match BF16 loss curves at nearly 2× Tensor Core throughput. See [ML Systems & Hardware](ml-systems-and-hardware.md).

### Extreme Sub-2-Bit Quantization (BitNet / 1.58-bit)

The mathematical limit of quantization is ternary weights. In exactly 1.58-bit models, every weight $W_{ij} \in \{-1, 0, 1\}$ (requiring $\log_2 3 \approx 1.58$ bits per weight). This eliminates floating-point multiplication entirely:

$$Y = WX \implies Y_{ij} = \sum_{k:\, W_{ik}=1} X_{kj} - \sum_{k:\, W_{ik}=-1} X_{kj}$$

All operations reduce to addition and subtraction, drastically cutting energy consumption and enabling efficient hardware implementations without FP16 multiply units.

### KV Cache Compression & Vector Quantization (e.g., TurboQuant)

In autoregressive decoding, the **KV cache** — storing all past tokens' key ($K$) and value ($V$) vectors — grows $O(n)$ with sequence length, creating severe HBM capacity and bandwidth bottlenecks at long context.

One active line of research compresses the KV cache via randomized rotations and residual quantization — for example, **TurboQuant** (Zandieh et al., 2025), which compresses 16-bit KV caches to ~3 bits without calibration data via a two-stage pipeline:

```mermaid
graph LR
    KV["16-bit KV Cache"] --> PQ["PolarQuant\n(Random Orthogonal Rotation)"]
    PQ -->|"Outliers suppressed"| Q["3-bit Quantization"]
    Q --> QJL["QJL Transform\n(1-bit residual correction)"]
    QJL --> Out["Compressed KV Cache"]
```

1. **Random Orthogonal Rotation (PolarQuant / Hadamard transforms):** applying an orthogonal matrix $R$ ($\tilde{X} = RX$) spreads large outlier activation spikes uniformly across all dimensions, suppressing quantization clipping errors (the same mathematical principle behind QuaRot and SpinQuant).
2. **QJL (Quantized Johnson-Lindenstrauss):** a 1-bit unbiased residual inner-product estimator applied to the quantization error so attention logits remain statistically unbiased.

Architectural KV compression (GQA, MLA, sliding-window / hybrid attention) and quantization are complementary and often combined in production serving engines.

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

### Multi-Head Latent Attention (MLA) & Hybrid Attention / SSMs

**Multi-Head Latent Attention (MLA)** (DeepSeek-V2/V3): instead of caching separate full-rank $K$ and $V$ tensors per head, project the hidden state $h_t$ down into a single shared low-rank **latent vector** $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$ ($d_c \ll h \cdot d_h$) and cache *only* $c_t^{KV}$. During decoding, the up-projection matrices $W^{UK}, W^{UV}$ can be **algebraically absorbed** into $W^Q$ and $W^O$ so keys/values are never materialized at full size — shrinking the KV cache by >90% while *exceeding* GQA quality.

**Hybrid Attention + State Space Models (SSMs) & Sliding Window Attention:** full global attention is only strictly necessary in a subset of layers. Modern long-context models mix:
- **Alternating Local Sliding-Window & Global Attention** (e.g., Gemma 2/3, Mistral): caps KV cache growth in local layers to window size $W$.
- **Linear Attention / Structured State Space Models** (Mamba-2, Gated DeltaNet, Jamba, MiniMax): maintain a fixed-size recurrent state $S_t \in \mathbb{R}^{d_k \times d_v}$ with $O(1)$ memory per token, interleaved with periodic full-attention layers for exact needle-in-a-haystack retrieval.

### Speculative Decoding

Autoregressive decoding generates one token per forward pass — memory-bandwidth bound at small batch sizes. **Speculative decoding** uses a small draft model $M_q$ (or multi-token prediction heads / Medusa / EAGLE) to generate $\gamma$ candidate tokens cheaply, then verifies all $\gamma$ tokens in a single parallel forward pass of the large target model $M_p$:

- Accept token $x_i$ if $q(x_i) \leq p(x_i)$ (always accept)
- If $q(x_i) > p(x_i)$, accept with probability $p(x_i)/q(x_i)$; upon first rejection, resample from the normalized residual distribution $\text{norm}(\max(0, p(x) - q(x)))$

The acceptance criterion guarantees the output distribution is **mathematically identical** to sampling from $M_p$ alone. For average token acceptance rate $\alpha$ and draft-to-target latency ratio $c = T_{\text{draft}}/T_{\text{target}}$, the expected number of tokens generated per step (including the bonus token) and expected wall-clock speedup (Leviathan et al., 2023) are:

$$\mathbb{E}[\text{tokens per step}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad \text{Speedup} = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$$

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

### Architectural Parameter Sharing vs. Hybrid Layer Patterns

Two distinct memory-saving architectural techniques are often conflated:
- **Cross-layer parameter sharing** (ALBERT, MobileLLM, Universal Transformers): reuses weight matrices across depth ($W_l \equiv W_{l'}$), acting as an implicit recurrence that lowers parameter count at fixed FLOPs.
- **Input/output embedding tying & alternating attention** (e.g., Gemma 2): ties token input and output unembedding weights (saving $V \times d$ parameters) and alternates **local sliding-window attention** with **global attention** every other layer to cut KV-cache memory in half without sharing layer weights.

---

## Reasoning & Inference-Time Compute

### RLVR (Long-CoT Reasoning) vs. Process Reward Models (PRMs)

There are two primary paradigms for scaling **test-time compute**:

1. **Internalized Reasoning via RLVR (dominant paradigm in o1/o3, DeepSeek-R1, Gemini Thinking):** rather than relying on an external step-level scorer and tree search, the model is trained with online reinforcement learning (e.g., **GRPO**) using **verifiable outcome rewards** (math answer match, unit test pass). DeepSeek-R1 explicitly demonstrated that PRMs and MCTS are difficult to scale cleanly due to step-definition ambiguity, reward hacking, and search overhead — whereas RLVR naturally elicits emergent long-horizon chain-of-thought behaviors (self-verification, backtracking, hypothesis testing) inside a single serialized generation stream. See [Post-Training, RLVR & Agents](post-training-and-rlvr.md) for the full GRPO derivation and dynamics.

2. **External Verification & Search (Best-of-N, PRMs, Verifier-Guided Search):** classical **outcome reward models** (ORMs) score only the final answer, whereas **Process Reward Models** (PRMs) score each intermediate step $s_i$ to prune bad branches during beam search or MCTS:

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

### Best-of-N and Parallel Test-Time Compute

For a generator with per-sample solve rate $p$ and an oracle verifier, sampling $N$ independent trajectories gives:

$$P(\text{at least one correct}) = 1 - (1-p)^N$$

In frontier systems, **sequential test-time compute** (longer RL-trained CoT) and **parallel test-time compute** (Best-of-N, majority voting, verifier-guided selection) are combined depending on latency constraints and task verifiability.

---

## Resources

### Key Papers (All Free)

**Scaling Laws**
- Chinchilla — Hoffmann et al., 2022: https://arxiv.org/abs/2203.15556
- Scaling Laws for Neural Language Models — Kaplan et al., 2020: https://arxiv.org/abs/2001.08361

**Mixture of Experts & Frontier Architectures**
- Switch Transformer — Fedus et al., 2021: https://arxiv.org/abs/2101.03961
- Mixtral of Experts — Jiang et al., 2024: https://arxiv.org/abs/2401.04088
- DeepSeek-V3 Technical Report (MLA, Aux-Loss-Free MoE, FP8) — DeepSeek-AI, 2024: https://arxiv.org/abs/2412.19437
- Mamba-2 (Transformers are SSMs) — Dao & Gu, 2024: https://arxiv.org/abs/2405.21060

**Quantization & KV Cache Compression**
- GPTQ — Frantar et al., 2022: https://arxiv.org/abs/2210.17323
- AWQ — Lin et al., 2023: https://arxiv.org/abs/2306.00978
- BitNet b1.58 — Ma et al., 2024: https://arxiv.org/abs/2402.17764
- TurboQuant — Zandieh et al., 2025: https://arxiv.org/abs/2504.19874

**Efficient Attention & Decoding**
- FlashAttention — Dao et al., 2022: https://arxiv.org/abs/2205.14135
- GQA — Ainslie et al., 2023: https://arxiv.org/abs/2305.13245
- Speculative Decoding — Leviathan et al., 2023: https://arxiv.org/abs/2211.17192

**Alignment & Reasoning**
- RLHF (InstructGPT) — Ouyang et al., 2022: https://arxiv.org/abs/2203.02155
- DPO — Rafailov et al., 2023: https://arxiv.org/abs/2305.18290
- DeepSeek-R1 (RLVR / GRPO) — DeepSeek-AI, 2025: https://arxiv.org/abs/2501.12948
- Let's Verify Step by Step (PRMs) — Lightman et al., 2023: https://arxiv.org/abs/2305.20050
- Scaling LLM Test-Time Compute — Snell et al., 2024: https://arxiv.org/abs/2408.03314

**Synthetic Data and Model Collapse**
- AI Models Collapse When Trained on AI-Generated Data — Shumailov et al., 2023: https://arxiv.org/abs/2305.17493

### Key Topics to Master (in order)

1. Chinchilla & inference-optimal scaling laws — compute-optimal $N$ and $D$, the data wall
2. Modern Mixture of Experts — top-$k$ routing, fine-grained/shared experts, aux-loss-free balancing, dropless MoE
3. Post-training quantization & native FP8 — PTQ, GPTQ Hessian compensation, AWQ activation-aware scaling, FP8 block scaling
4. Efficient attention & KV compression — FlashAttention tiling, GQA, MLA low-rank latent cache, hybrid SSMs, KV quantization (e.g., TurboQuant)
5. Speculative decoding — draft-then-verify acceptance math, exact distribution guarantee, speedup formula
6. Alignment & RLVR — RLHF/PPO, DPO closed-form derivation, GRPO and long-CoT reasoning via verifiable rewards
7. Test-time compute scaling — sequential CoT scaling vs. parallel Best-of-N / PRM search
8. Synthetic data & model collapse — distribution tail collapse, formal verifier grounding
