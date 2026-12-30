# Build-From-Scratch Capstones

## Overview

Reading textbooks and watching lectures builds vocabulary; **building, profiling, breaking, and ablating real systems** builds genuine understanding. These six capstones progress from single-GPU LLM fundamentals to custom GPU kernels, scaling laws, distributed training, and verifiable-reward RL.

Each project includes strict **verification criteria** so you can confirm your implementation is mathematically and numerically sound.

---

## Capstone 1: Modern LLM & Byte-Level BPE Tokenizer From Scratch

**Focus:** Core Modeling & Training | **Compute:** 1 GPU (e.g., RTX 4090 / A100 / H100)

### What to Build
1. **Byte-Level BPE Tokenizer** (no Hugging Face `tokenizers` library): regex pre-tokenization, pair-frequency merging, special token handling, exact encode/decode round-trip.
2. **Modern Decoder-Only Transformer** (no `nn.MultiheadAttention` or `nn.Transformer`):
   - Pre-RMSNorm, RoPE (with configurable base $\theta$), QK-Norm, GQA, SwiGLU FFN, KV cache for autoregressive generation.
   - Weight initialization with $1/\sqrt{2L}$ residual projection scaling.
3. **Training Loop:** AdamW + WSD (Warmup-Stable-Decay) schedule, gradient clipping, gradient accumulation, BF16 autocast with FP32 master weights, streaming dataloader over **FineWeb-Edu**.
4. **Telemetry Dashboard:** log train/val loss, global grad norm, per-layer activation RMS, update-to-weight ratio $\|\Delta W\|/\|W\|$, throughput (tok/s), and MFU.

### Verification Criteria
- Tokenizer passes 100% round-trip tests on arbitrary UTF-8, code, emojis, and whitespace.
- Cached autoregressive decoding matches full uncached forward-pass logits within `< 1e-4` (FP32) for every token position.
- Train a ~125M–300M model on 1B–3B tokens of FineWeb-Edu and verify clean validation loss drop during the WSD decay phase.

---

## Capstone 2: Custom Triton Kernels & Tiled FlashAttention

**Focus:** GPU Systems & Kernel Engineering | **Compute:** 1 NVIDIA GPU (A100 / H100 / RTX 4090)

### What to Build
1. **Fused RMSNorm + Residual Add** in Triton (forward + backward).
2. **Fused Online Cross-Entropy** in Triton (computes loss and gradients without materializing the full `[B*S, V]` FP32 softmax probability tensor in HBM).
3. **Tiled FlashAttention Forward Pass** (and optionally backward recomputation) in Triton using the online softmax recurrence with causal masking.
4. **Roofline & Profiling Report:** benchmark your kernels against naive PyTorch, `torch.compile`, and PyTorch SDPA (`F.scaled_dot_product_attention`) across sequence lengths $S \in \{512, 1024, 2048, 4096, 8192\}$, measuring achieved TFLOP/s and GB/s as a % of hardware roofline.

### Verification Criteria
- Numerical parity with FP32 reference (`torch.allclose` within BF16/FP16 tolerance) across non-power-of-2 sequence lengths and head dimensions.
- Memory consumption of your FlashAttention forward pass scales $O(S)$ rather than $O(S^2)$ (verify via `torch.cuda.max_memory_allocated()`).
- Capture an `nsys` or PyTorch Profiler trace demonstrating reduced HBM traffic vs. unfused PyTorch.

---

## Capstone 3: Mini Chinchilla IsoFLOP Study & $\mu$P Transfer Verification

**Focus:** Scaling Science & Empirical Research | **Compute:** 1–4 GPUs (~10–30 GPU-hours total)

### What to Build
1. **IsoFLOP Scaling Sweep:** pick 4 small compute budgets (e.g., $C \in \{10^{16}, 3\times 10^{16}, 10^{17}, 3\times 10^{17}\}$ FLOPs). At each budget, train 5 models spanning different $(N, D)$ aspect ratios with $6ND = C$, fit parabolas to find $N^*(C)$, fit the power law $N^*(C) \propto C^a$, and test your predicted optimal loss on a held-out larger budget $C_5 = 10^{18}$.
2. **$\mu$P Implementation & Coordinate Check:** implement both Standard Parameterization (SP) and $\mu$P (width scaling of init variance, LR, and $1/d_h$ attention scaling) in your Capstone 1 Transformer.
   - Run a **Coordinate Check** across widths $d \in \{128, 256, 512, 1024, 2048\}$ plotting $\|h^l\|_{\text{RMS}}$ and $\|\Delta h^l\|_{\text{RMS}}$.
   - Sweep learning rate across widths for both SP and $\mu$P, demonstrating that optimal $\eta^*$ drifts downward under SP but stays **constant** under $\mu$P.
3. **Optimizer Ablation (Bonus):** run an isoFLOP comparison of **AdamW vs. Muon** (hidden 2D matrices with Muon, embeddings/1D params with AdamW) with independent LR sweeps for each.

### Verification Criteria
- Clear plots: isoFLOP parabolas, power-law extrapolation fit with error bars, SP vs. $\mu$P LR-transfer curves, and flat $\mu$P coordinate-check lines.
- All comparisons are strictly **isoFLOP-matched** and independently LR-tuned.

---

## Capstone 4: Distributed Training From Raw Collectives (FSDP & Tensor Parallelism)

**Focus:** Distributed Systems | **Compute:** 2–8 GPUs on a single node (or multi-node cluster)

### What to Build
Using only low-level `torch.distributed` collectives (`all_reduce`, `reduce_scatter_tensor`, `all_gather_into_tensor`) — without wrapping in `DistributedDataParallel` or PyTorch `FSDP`:
1. **Custom ZeRO-1 / FSDP Sharded Trainer:** shard optimizer states (and optionally parameters/gradients) across $P$ ranks, prefetch weights with async `AllGather`, and reduce gradients with `ReduceScatter` overlapped via backward hooks.
2. **Custom Megatron Tensor + Sequence Parallelism:** implement `ColumnParallelLinear` and `RowParallelLinear` for your Transformer MLP and Attention blocks with only 2 collectives per layer.
3. **Scaling & MFU Benchmark:** measure throughput, peak VRAM per GPU, and scaling efficiency from $1 \to 2 \to 4 \to 8$ GPUs; profile communication vs. compute overlap.

### Verification Criteria
- **Numerical equivalence:** running 50 training steps on 1 GPU vs. 4 GPUs (with identical global batch and seed) produces matching parameter norms and losses within floating-point reduction tolerance (`< 1e-5` in FP32).
- Peak per-GPU memory matches your analytical formula ($16N/P$ static + activations) within ~10%.

---

## Capstone 5: RLVR / GRPO Reasoning Trainer From Scratch

**Focus:** Post-Training & Reasoning | **Compute:** 1–4 GPUs (using a 0.5B–3B open base model such as Qwen2.5-1.5B/3B)

### What to Build
1. **Deterministic Verifier Environment:** build a programmatic reward verifier for a verifiable reasoning task (e.g., **Countdown** arithmetic game, **GSM8K / MATH** symbolic verification, or **Python unit-test execution** in a sandboxed subprocess with timeouts).
2. **GRPO Trainer From Scratch** (no heavy RL framework wrapper):
   - Sample $G = 8\text{–}16$ rollouts per prompt, score via verifier, compute group-relative advantages, clipped PPO ratio, and Schulman $k_3$ KL penalty.
   - Implement **controlled ablations** comparing: (a) vanilla GRPO vs. **Dr. GRPO** (removing length & std biases) or **RLOO**, and (b) symmetric clipping vs. **DAPO Clip-Higher**.
3. **Evaluation Harness:** evaluate checkpoints using unbiased $\widehat{\text{pass}@1}$ and $\widehat{\text{pass}@8}$ ($n = 16$ samples) with **paired bootstrap confidence intervals** against the base model.

### Verification Criteria
- Track and plot four curves over training steps: (1) held-out Pass@1 & Pass@8, (2) mean response length, (3) policy token entropy, and (4) KL divergence vs. $\pi_{\text{ref}}$.
- Inspect qualitative reasoning traces for emergent behaviors (self-checking, backtracking) and document at least one failure mode you encountered and fixed (e.g., format hacking, length collapse, or entropy collapse).

---

## Capstone 6: Open Reproduction or Systems Contribution

**Focus:** Independent Research & Engineering | **Compute:** Flexible

Pick **one** end-to-end public project and execute it cleanly:
1. **Paper Reproduction + Controlled Ablation:** reproduce a recent paper (e.g., MLA, auxiliary-loss-free MoE, Flow Matching DiT, JumpReLU SAEs, or an optimizer/RLVR variant) on open data, verify its main claim, and test a follow-up hypothesis (including negative results if rigorously diagnosed).
2. **Open-Source Speedrun or Infrastructure Contribution:**
   - Contribute a kernel, parallelism optimization, or bug fix to `vLLM`, `SGLang`, `TorchTitan`, `veRL`, `Triton`, or `TransformerLens`.
   - Submit a verified training speedup experiment to `modded-nanogpt`.

### Standards for Clean Technical Work
- **Reproducibility:** single command to run, pinned dependencies, clean configs, no sprawling undocumented notebooks.
- **Quantitative rigor:** wall-clock timings, FLOPs/MFU numbers, error bars, and unit tests against reference implementations.
- **Clear technical writing:** a concise 1–2 page writeup explaining the hypothesis, exact math, profiler/ablation plots, what failed, and what changed.
