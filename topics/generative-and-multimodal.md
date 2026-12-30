# Generative & Multimodal Models

## Overview

Modern AI extends far beyond text-only language models to unified **multimodal foundation models** (processing and generating text, images, audio, and video) alongside continuous generative models for images, video, and world simulation. Mathematically, this domain has converged around two clean pillars: **Flow Matching / Rectified Flows** with **Diffusion Transformers (DiT)** for continuous media, and **native multimodal Transformers** unifying discrete and continuous modalities.

---

## Score-Based SDEs to Flow Matching

Classical DDPMs (see [Computer Vision](computer-vision.md)) formulated generation via discrete Markov noising chains and $\varepsilon$-prediction. Modern generative modeling unifies diffusion and continuous normalizing flows cleanly in continuous time $t \in [0, 1]$.

### Score-Based Generative Modeling & Probability Flow ODE

Song et al. (2021) showed that adding noise over continuous time is governed by an Itô Stochastic Differential Equation (SDE):

$$dx = f(x, t)\,dt + g(t)\,dw$$

Its time-reversal depends only on the **score function** $\nabla_x \log p_t(x)$, and shares exact marginal distributions $p_t(x)$ with a deterministic **Probability Flow ODE**:

$$dx = \left[f(x, t) - \frac{1}{2}g(t)^2 \nabla_x \log p_t(x)\right] dt$$

This allows fast deterministic ODE solvers (Euler, Heun, DPM-Solver) and exact log-likelihood computation via the instantaneous change-of-variables formula.

### Flow Matching & Rectified Flows

Rather than defining complex variance schedules and stochastic SDEs, **Flow Matching** (Lipman et al., 2023) and **Rectified Flows** (Liu et al., 2022) directly learn a time-dependent **velocity field** $v_\theta(x_t, t)$ governed by the ODE:

$$\frac{dx_t}{dt} = v_\theta(x_t, t), \qquad x_0 \sim p_0 = \mathcal{N}(0, I), \quad x_1 \sim p_{\text{data}}$$

**Linear (Optimal Transport) Interpolation Path:** given a noise sample $x_0 \sim \mathcal{N}(0, I)$ and data sample $x_1 \sim p_{\text{data}}$, define the straight-line path:

$$x_t = (1 - t) x_0 + t x_1, \qquad u_t(x_t \mid x_0, x_1) = \frac{dx_t}{dt} = x_1 - x_0$$

**Conditional Flow Matching (CFM) Loss:** remarkably, regressing $v_\theta(x_t, t)$ onto the conditional velocity $x_1 - x_0$ has the **exact same gradient** as regressing onto the intractable marginal vector field $u_t(x_t)$:

$$L_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\; x_0 \sim \mathcal{N}(0, I),\; x_1 \sim p_{\text{data}}}\!\left[\left\|v_\theta\big((1-t)x_0 + t x_1,\; t\big) - (x_1 - x_0)\right\|^2\right]$$

```mermaid
graph LR
    X0["Noise x₀ ~ N(0, I)\n(t = 0)"] -->|"Straight-line ODE:\ndx/dt = v_θ(xₜ, t)"| Xt["Interpolated State\nxₜ = (1−t)x₀ + t·x₁"]
    Xt -->|"Euler / Midpoint steps"| X1["Generated Data x₁\n(t = 1)"]
```

**Why Flow Matching superseded DDPM $\varepsilon$-prediction** (used in Stable Diffusion 3, Flux, Movie Gen, Wan, Sora-class models):
1. **Straighter trajectories:** linear paths have much lower curvature than variance-preserving DDPM paths, enabling high-quality generation in 10–30 ODE steps (and 1–4 steps after reflow/consistency distillation).
2. **Simpler math & logit-normal time sampling:** sampling $t = \sigma(z)$ with $z \sim \mathcal{N}(0, 1)$ concentrates training capacity on the hardest intermediate noise levels ($t \approx 0.5$) rather than trivial endpoints.
3. **Resolution-aware timestep shifting:** higher-resolution images/videos have more redundant pixels (higher signal-to-noise ratio at a given $t$), so frontier recipes shift $t$ toward noisier regimes as pixel count increases.

### Classifier-Free Guidance (CFG)

To trade sample diversity for prompt fidelity without an external classifier, randomly drop the text conditioning $c \to \varnothing$ during training (10–20% of steps) and extrapolate at inference with guidance scale $w > 1$:

$$\tilde{v}_\theta(x_t, t, c) = v_\theta(x_t, t, \varnothing) + w \cdot \left(v_\theta(x_t, t, c) - v_\theta(x_t, t, \varnothing)\right)$$

---

## Latent Space & Diffusion Transformers (DiT)

Operating directly in raw pixel space ($1024 \times 1024 \times 3$ or $128$-frame video) is quadratically prohibitive. Frontier visual/video generators compress media into a compact latent space first:

1. **Continuous VAEs (KL-regularized autoencoders):** compress an image $H \times W \times 3 \to (H/8) \times (W/8) \times C_z$ (typically $C_z = 16$ channels for modern models like SD3/Flux, up from 4 in SD1.5, to preserve fine text and faces) and compress video spatiotemporally ($T \times H \times W \to (T/4) \times (H/8) \times (W/8)$) with causal 3D convolutions.
2. **Discrete Tokenizers (VQ-VAE, VQ-GAN, FSQ):** map continuous latent patches to discrete codebook indices $z_q \in \{1, \ldots, K\}$ so visual/audio data can be modeled autoregressively with next-token cross-entropy loss (Finite Scalar Quantization / FSQ replaces unstable codebook EMA updates with simple bounded scalar rounding).

**Diffusion Transformer (DiT, Peebles & Xie 2023):** replaces the U-Net backbone with a scalable Transformer operating on spatiotemporal patches ("patchify" latent tensor into tokens). Conditioning (timestep $t$ + class/text embedding $c$) is injected via **adaLN-Zero** (Adaptive LayerNorm predicting shift $\beta$, scale $\gamma$, and residual gate $\alpha$ initialized to zero) and **MMDiT** (joint multi-modal self-attention over concatenated text and image tokens with separate modality-specific projection weights). DiTs inherit clean Transformer scaling laws: increasing model FLOPs monotonically improves FID and visual fidelity.

---

## Vision-Language & Native Multimodal Architectures

Modern frontier models (Gemini, GPT-4o, Claude, Qwen-VL) process arbitrary interleaved sequences of text, images, audio, and video. Two architectural paradigms dominate:

```mermaid
graph TD
    subgraph Late["Late-Fusion / Modular VLM (LLaVA / Qwen-VL style)"]
        direction LR
        Img1["Image"] --> ViT["Pretrained ViT\n(SigLIP / CLIP)"]
        ViT --> Proj["MLP / Resampler\nProjector"]
        Txt1["Text Tokens"] --> LLM1["Pretrained LLM\n(Decoder)"]
        Proj --> LLM1
    end

    subgraph Early["Early-Fusion / Native Multimodal (Chameleon / Gemini style)"]
        direction LR
        Img2["Image / Audio /\nVideo"] --> Tok["Unified Patch /\nDiscrete Tokenizer"]
        Txt2["Text Tokens"] --> LLM2["Single Joint Multimodal\nTransformer"]
        Tok --> LLM2
    end
```

### 1. Contrastive Vision Encoders (CLIP & SigLIP)
- **CLIP (Radford et al., 2021):** trains paired image encoder $f$ and text encoder $g$ over batches of $B$ image-text pairs using symmetric InfoNCE loss (softmax over $B \times B$ similarity matrix).
- **SigLIP (Zhai et al., 2023):** replaces global batch softmax with **pairwise sigmoid binary cross-entropy**, eliminating cross-device `AllGather` softmax bottlenecks and improving small-batch and large-batch scaling.

### 2. Handling Arbitrary Aspect Ratios & Video
- **Dynamic Resolution / AnyRes / NaViT:** squashing a $2000 \times 400$ screenshot to $336 \times 336$ destroys OCR and UI details. Modern VLMs use **native-resolution patch packing** (NaViT / Qwen2-VL with 2D-RoPE / M-RoPE) or tile-splitting with a global thumbnail to preserve aspect ratio and crisp text.
- **Audio & Real-Time Speech:** audio is tokenized either via continuous Mel-spectrogram / Whisper encoders or neural audio codecs (EnCodec, Mimi — residual vector quantization at ~12.5–50 Hz), enabling end-to-end low-latency voice-to-voice Transformers without brittle ASR → LLM → TTS pipelines.

### 3. Unified Understanding + Generation
Frontier multimodal research increasingly unifies **autoregressive discrete next-token prediction** (for text/reasoning) with **continuous Flow Matching / diffusion heads** (Transfusion, Show-o, Bagel) inside a single backbone — using causal attention over text tokens and bidirectional attention within each image/video latent block.

---

## Resources

### Primary Courses & Tutorials (All Free)

**MIT 6.S184 — Introduction to Flow Matching and Diffusion Models** (Holderrieth & Erives, 2025)
Rigorous, self-contained free course and lecture notes covering SDEs, Probability Flow ODEs, Flow Matching, and guidance from first principles.
- https://diffusion.csail.mit.edu/

**Stanford CS231N — Vision Transformers, Diffusion & Multimodal Modules**
- http://cs231n.stanford.edu/

### Key Papers (All Free)

- Score-Based Generative Modeling through SDEs — Song et al., 2021: https://arxiv.org/abs/2011.13456
- Flow Matching for Generative Modeling — Lipman et al., 2023: https://arxiv.org/abs/2210.02747
- Flow Straight and Fast (Rectified Flow) — Liu et al., 2022: https://arxiv.org/abs/2209.03003
- Scalable Diffusion Models with Transformers (DiT) — Peebles & Xie, 2023: https://arxiv.org/abs/2212.09748
- Scaling Rectified Flow Transformers (SD3 / MMDiT) — Esser et al., 2024: https://arxiv.org/abs/2403.03206
- SigLIP (Sigmoid Loss for Language Image Pre-Training) — Zhai et al., 2023: https://arxiv.org/abs/2303.15343
- NaViT (Patch n' Pack Native Resolution ViT) — Dehghani et al., 2023: https://arxiv.org/abs/2307.06304
- Transfusion (Predict the Next Token and Diffuse Images with One Multi-Modal Model) — Zhou et al., 2024: https://arxiv.org/abs/2408.11039

### Key Topics to Master (in order)

1. Score-based generative modeling — score matching, reverse SDE, Probability Flow ODE
2. Flow Matching & Rectified Flows — linear interpolation path, CFM loss derivation, why it beats DDPM
3. Classifier-Free Guidance (CFG) & timestep shifting for high-resolution media
4. Latent compression — continuous VAEs (spatial + causal 3D video) vs. discrete tokenizers (VQ-VAE, FSQ)
5. Diffusion Transformers (DiT) & MMDiT — patchification, adaLN-Zero, joint text-vision attention
6. Contrastive pretraining — CLIP InfoNCE vs. SigLIP pairwise sigmoid loss
7. Multimodal LLM architectures — late-fusion ViT+projector vs. early-fusion native multimodal, AnyRes / 2D-RoPE
8. Unified understanding + generation — autoregressive + diffusion hybrid models
