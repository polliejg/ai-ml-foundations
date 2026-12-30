# Scaling Laws & Training Dynamics

## Overview

Large-scale pretraining runs cost tens to hundreds of millions of dollars — you do not get multiple tries to tune learning rates, architecture ratios, or data mixtures at 100B+ scale. Instead, large-scale training relies on **predictive science**: fitting scaling laws on small compute budgets, transferring hyperparameters zero-shot via **$\mu$P**, engineering architectural stability to eliminate loss spikes, and curating trillion-token data mixtures systematically.

---

## Scaling Laws: Beyond Basic Chinchilla

### 1. Compute-Optimal Scaling (Chinchilla)

For a fixed pretraining FLOP budget $C \approx 6ND$, Chinchilla (Hoffmann et al., 2022) modeled validation cross-entropy loss as:

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

Minimizing $L(N, D)$ subject to $6ND = C$ via Lagrange multipliers yields:

$$N^*(C) \propto C^a, \qquad D^*(C) \propto C^b, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.5, \quad b = \frac{\alpha}{\alpha + \beta} \approx 0.5$$

In practice, Chinchilla's compute-optimal ratio is roughly **$D/N \approx 20$ tokens per parameter** (e.g., 70B parameters on 1.4T tokens).

### 2. Inference-Optimal Scaling ("Overtraining")

Chinchilla minimizes *training* compute, ignoring inference cost. If a model will serve billions of queries, a smaller model trained on far more tokens is much cheaper over its total lifecycle (**training + inference FLOPs**).

Modern frontier dense models deliberately **overtrain** by $5\times$–$50\times$ beyond Chinchilla-optimal (e.g., Llama-3 8B trained on 15T tokens: $D/N \approx 1,875$, nearly $100\times$ Chinchilla!). Formalizing total lifecycle compute $C_{\text{total}} = 6ND + 2 N D_{\text{inf}}$ shifts the optimum sharply toward smaller $N$ and larger $D$.

### 3. Fitting IsoFLOP Curves in Practice

To predict optimal $(N^*, D^*)$ for a massive target run without guessing:
1. Choose 4–5 small compute budgets $C_1 < C_2 < \cdots < C_k$ (e.g., $10^{17}$ to $10^{20}$ FLOPs).
2. For each fixed $C_i$, train 5–7 models spanning different $(N, D)$ ratios with $6ND = C_i$.
3. Fit a parabola to $\log N$ vs. validation loss for each $C_i$ to locate the minimum $N^*(C_i)$.
4. Fit a power law $\log N^*(C) = a \log C + c$ across budgets and extrapolate to target $C_{\text{target}}$.

### 4. Data-Constrained Scaling Laws

When unique high-quality tokens $U$ are exhausted and data is repeated $R$ times, Muennighoff et al. (2023) showed diminishing returns governed by effective data $D'$ with decay constant $R_D^* \approx 15$: repeating data up to ~4 epochs yields nearly the same value as fresh data, after which marginal returns drop exponentially.

---

## $\mu$P (Maximal Update Parameterization)

### Why Standard Parameterization (SP) Breaks at Scale

Under Standard Parameterization (He/Xavier init with fixed AdamW learning rate $\eta$), as network width $d$ increases:
- Optimal learning rate **drifts downward** as width grows (an LR tuned at $d=256$ diverges at $d=4096$).
- Hidden activations or feature updates either blow up or vanish into the lazy **NTK regime** (weights barely move from initialization, killing feature learning).

**$\mu$P (Yang et al., 2022)** derives the unique scaling of initialization variance, learning rates, and output multipliers with width $d$ (base width $d_0$, width ratio $m = d / d_0$) such that:
1. Activations at initialization stay $\Theta(1)$ at every layer.
2. Feature updates $\Delta h^l = \Theta(1)$ (maximal feature learning — neither exploding nor vanishing) at every step regardless of width.

### $\mu$P Scaling Table for AdamW (Width Ratio $m = d / d_0$)

| Layer Type | Init Variance $\sigma^2$ | AdamW Learning Rate $\eta$ | Forward Multiplier |
|---|---|---|---|
| **Input / Embedding** ($d_{\text{in}}$ fixed, $d_{\text{out}} = d$) | $\Theta(1)$ | $\Theta(1)$ | $\Theta(1)$ |
| **Hidden Weights** ($d \times d$) | $\Theta(1/d)$ | $\Theta(1/m)$ | $1$ |
| **Attention Logits** ($QK^\top$) | — | — | **$1/d_h$** (not $1/\sqrt{d_h}$!) |
| **Output / Unembedding** ($d_{\text{in}} = d$, $d_{\text{out}}$ fixed) | $\Theta(1/d^2)$ (or $0$) | $\Theta(1/m)$ | $1/m$ (equiv. to scaling weights) |

**Result — Zero-Shot Hyperparameter Transfer ($\mu$Transfer):** tune learning rate, initialization scale, and schedules on a tiny proxy model ($d_0 = 256$, ~50M params) and transfer them **directly** to a 10B–100B+ target model without re-tuning!

**Verification ("Coordinate Check"):** plot the RMS norm of activations $\|h^l\|_{\text{RMS}}$ and their single-step change $\|\Delta h^l\|_{\text{RMS}}$ across widths $d \in \{128, 256, 512, 1024, 2048\}$ over 10 steps. Under valid $\mu$P, all curves stay flat (width-independent); any divergence or collapse with width immediately reveals a bug in your parameterization.

---

## Training Stability Engineering

Large runs fail unpredictably via **loss spikes** and **irreversible divergence**. Frontier pretraining stacks specific architectural and numerical defenses:

```mermaid
graph LR
    Instab["Common Frontier Failure Modes"]
    Instab --> Att["Attention Logit Explosion\n(Entropy Collapse)"]
    Instab --> Soft["Output Logit Drift\n(Unbounded Softmax Offset)"]
    Instab --> Res["Residual Stream Growth\nwith Depth L"]
    Instab --> Grad["Bad Data Batch /\nFP8 Outlier Spike"]

    Att -->|"Fix"| QKN["QK-Norm +\nLogit Soft-Capping"]
    Soft -->|"Fix"| ZL["Router / Output Z-Loss\nλ · (log Z)²"]
    Res -->|"Fix"| RS["Pre-RMSNorm +\nResidual Init 1/√(2L)"]
    Grad -->|"Fix"| GC["Grad Clipping +\nSkip-Batch / Data Scrub"]
```

- **Pre-RMSNorm & QK-Norm:** normalizing $Q$ and $K$ before the dot product bounds attention logit variance, preventing attention heads from collapsing to one-hot spikes.
- **Attention & Output Logit Soft-Capping (Gemma 2):** $\text{cap} \cdot \tanh(z / \text{cap})$ smoothly bounds extreme logits without hard clipping gradients to zero too early.
- **Z-Loss (PaLM / Chameleon):** softmax is shift-invariant ($\text{softmax}(z + c) = \text{softmax}(z)$), allowing logits to drift to huge magnitudes where BF16 loses precision. Adding $L_z = \lambda (\log \sum_j e^{z_j})^2$ (with $\lambda \approx 10^{-4}$) anchors $\log Z \approx 0$.
- **Residual Output Projection Scaling:** initialize residual branch output projections ($W^O$, $W_{\text{down}}$) with std $\sigma / \sqrt{2L}$ so residual stream variance stays $O(1)$ at depth $L$.
- **AdamW $\beta_2$ and $\varepsilon$ tuning:** lowering $\beta_2$ from $0.999 \to 0.95$ lets the second-moment accumulator react faster to sudden gradient spikes in LLM pretraining.

### Telemetry Every Frontier Engineer Monitors
1. Train & validation loss (plus per-domain loss: code, math, web, long-context)
2. Global gradient norm (before clipping) and clip fraction
3. Per-layer activation RMS norms, weight norms, and update-to-weight ratio $\|\Delta W\| / \|W\|$
4. Max attention logit per layer & attention entropy
5. MoE expert load balance & token drop rate

---

## Learning Rate Schedules & Modern Optimizers

- **WSD (Warmup-Stable-Decay):** linear warmup → long constant-LR plateau → rapid decay (last 10–20% of tokens, often paired with higher-quality "annealing" data). Unlike cosine decay, WSD allows **continual pretraining** and branching multiple annealed checkpoints from the same base trajectory without committing upfront to total token budget $D$.
- **Matrix-Aware Optimizers (Muon, SOAP):** as covered in [Optimization](optimization.md), Muon orthogonalizes 2D momentum updates via Newton-Schulz iterations (spectral-norm steepest descent), delivering substantial step-count speedups and lower optimizer memory than AdamW.

---

## Pretraining Data Engineering & Mixing Laws

Data quality routinely outweighs architectural tweaks by an order of magnitude in effective compute:

1. **Extraction & Cleaning:** HTML text extraction (`trafilatura`, `resiliparse`), language ID, heuristic filtering (document length, symbol ratios, boilerplate removal), PII scrubbing.
2. **Deduplication:** exact substring dedup + fuzzy document dedup via **MinHash + Locality-Sensitive Hashing (LSH)** (Jaccard similarity threshold ~0.8). Deduplication reduces memorization and improves generalization sharply.
3. **Model-Based Quality Filtering:** train lightweight classifiers (e.g., fastText or small LLM-distilled scorers as in **FineWeb-Edu** and **DCLM**) to score educational/reasoning quality, filtering trillions of web pages down to high-signal corpora.
4. **Data Mixing & Curriculum (Mid-Training / Annealing):**
   - Optimize domain weights (web, code, math, academic, multilingual) using small-scale proxy runs (**DoReMi**, **RegMix**).
   - **Multi-stage training (Pretrain → Mid-train / Context Extension → Annealing):** train the bulk of tokens on broad web + code at 4K–8K context; then shift during mid-training to high-quality math, code, synthetic textbooks, and 32K–1M long-context documents (adjusting RoPE base frequency $\theta$ via ABF / YaRN) while decaying the learning rate.

---

## Resources

### Primary Courses & Technical Reports (All Free)

**Stanford CS336 — Scaling Laws & Data Modules**
- https://stanford-cs336.github.io/

**The Llama 3 Herd of Models** — Dubey et al. (Meta, 2024)
Detailed breakdown of scaling laws, data filtering, annealing, context extension, and stability at 405B scale.
- https://arxiv.org/abs/2407.21783

**DeepSeek-V3 Technical Report** — DeepSeek-AI (2024)
End-to-end blueprint of frontier pretraining: MLA, aux-loss-free MoE, multi-token prediction, FP8, and zero loss spikes.
- https://arxiv.org/abs/2412.19437

### Key Papers (All Free)

- Chinchilla Scaling Laws — Hoffmann et al., 2022: https://arxiv.org/abs/2203.15556
- Scaling Data-Constrained Language Models — Muennighoff et al., 2023: https://arxiv.org/abs/2305.16264
- Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer ($\mu$P) — Yang et al., 2022: https://arxiv.org/abs/2203.03466
- Small-scale proxies for large-scale Transformer training instabilities (QK-norm, z-loss) — Wortsman et al., 2023: https://arxiv.org/abs/2309.14322
- The FineWeb Datasets & DCLM (Data Curation) — Penedo et al., 2024 & Li et al., 2024: https://arxiv.org/abs/2406.17557 | https://arxiv.org/abs/2406.11794
- Muon Optimizer — Jordan et al., 2024: https://kellerjordan.github.io/posts/muon/

### Key Topics to Master (in order)

1. Chinchilla scaling laws & Lagrange multiplier derivation of $N^*, D^*$
2. Inference-optimal (overtraining) scaling & isoFLOP curve fitting
3. Data-constrained scaling laws & repetition decay
4. $\mu$P parameterization — SP vs. $\mu$P table, $\mu$Transfer, and running a Coordinate Check
5. Stability engineering — Pre-RMSNorm, QK-Norm, logit soft-capping, z-loss, residual init scaling
6. WSD learning rate schedules & annealing / mid-training stages
7. Pretraining data pipelines — MinHash/LSH dedup, model-based filtering, data mixing laws
8. Training telemetry — diagnosing loss spikes, gradient norms, and attention entropy collapse
