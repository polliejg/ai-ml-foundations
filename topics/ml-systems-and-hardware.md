# ML Systems & Hardware

## Overview

Modern AI progress is inseparable from hardware physics. Training and serving large models requires co-designing algorithms around memory hierarchies, interconnect bandwidth, and floating-point arithmetic units. Performing a quick roofline calculation, diagnosing why a model gets 20% instead of 50% MFU, and reasoning about kernel fusion and FP8 numerics are foundational skills for both researchers and systems engineers.

---

## GPU & Accelerator Architecture

Modern AI accelerators (NVIDIA H100/B200 GPUs, Google TPU v5p/v6e) are massively parallel matrix-multiplication engines constrained by a steep memory hierarchy:

```mermaid
graph TD
    HBM["HBM3 / HBM3e (Global Memory)\n80–192 GB | ~3.35–8 TB/s | High Latency"]
    L2["L2 Cache\n~50–100 MB | Shared Across SMs"]
    SRAM["Shared Memory / SRAM (On-Chip per SM)\n~228 KB/SM | ~20–30 TB/s Aggregate"]
    REG["Register File & Tensor Cores\nImmediate Access | ~989 TFLOP/s BF16 (H100)"]

    HBM <-->|"Bottleneck (Memory Wall)"| L2
    L2 <--> SRAM
    SRAM <--> REG
```

### Key Architectural Concepts

- **Streaming Multiprocessors (SMs):** an H100 SXM has 132 SMs, each containing CUDA cores (scalar FP32/INT32), Tensor Cores (dense matrix multiply-accumulate `D = A × B + C` on $16 \times 8 \times 16$ or $64 \times N \times 16$ tiles), registers, and fast on-chip SRAM (shared memory).
- **SIMT & Warps:** threads execute in lockstep groups of 32 (**warps**). Divergent branches inside a warp serialize execution; consecutive threads accessing consecutive HBM addresses enable **coalesced memory transactions** (maximizing effective bandwidth).
- **Latency Hiding & Occupancy:** GPUs do not rely on large caches to hide HBM latency (~400+ cycles); instead they keep many warps resident per SM and switch to ready warps every cycle while others wait on memory loads. Too many registers or too much shared memory per thread block lowers occupancy and exposes memory latency.
- **Asynchronous Copy & TMA (Hopper/Blackwell):** Tensor Memory Accelerator (TMA) hardware offloads multi-dimensional tile transfers from HBM → SRAM directly, allowing warps to overlap Tensor Core math with the next tile's memory load (**software pipelining / double buffering**).

---

## The Roofline Model & Arithmetic Intensity

Every kernel's runtime is bounded by the slower of **compute time** and **memory-transfer time**:

$$T_{\text{kernel}} \geq \max\!\left(\frac{\text{FLOPs}}{F_{\text{peak}}},\; \frac{\text{Bytes}}{B_{\text{HBM}}}\right)$$

Define **Arithmetic Intensity** (operational intensity) $I$ and the hardware **Ridge Point** $I_{\text{ridge}}$:

$$I = \frac{\text{FLOPs}}{\text{Bytes transferred from HBM}} \quad [\text{FLOP/byte}], \qquad I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}}$$

- **Memory-bandwidth bound ($I < I_{\text{ridge}}$):** Tensor Cores sit idle waiting on HBM. Speeding up the op requires moving fewer bytes (fusion, quantization, tiling), not reducing FLOPs.
- **Compute bound ($I \geq I_{\text{ridge}}$):** Tensor Cores are saturated. Speeding up the op requires lower precision (BF16 → FP8/FP4), sparsity, or fewer FLOPs.

**Concrete Example — NVIDIA H100 SXM (BF16):**
- Peak BF16 Tensor Core throughput: $F_{\text{peak}} \approx 989\text{ TFLOP/s}$ (dense, no sparsity)
- HBM3 bandwidth: $B_{\text{HBM}} \approx 3.35\text{ TB/s}$
- Ridge point: $I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295\text{ FLOP/byte}}$

### Applying Roofline to a Linear Layer (Prefill vs. Decode)

Consider a BF16 matrix multiply $Y = X W$ where $X \in \mathbb{R}^{B \times d_{\text{in}}}$ ($B$ tokens in the batch) and $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$:
- **FLOPs:** $2 B d_{\text{in}} d_{\text{out}}$ (multiply + add)
- **Bytes (BF16 = 2 bytes):** $2(B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}})$

For large hidden dims ($d_{\text{in}}, d_{\text{out}} \gg B$), weight loading dominates bytes, giving:

$$I \approx \frac{2 B d_{\text{in}} d_{\text{out}}}{2 d_{\text{in}} d_{\text{out}}} = B \text{ FLOP/byte}$$

This single equation explains LLM inference physics:
- **Autoregressive Decode at batch size $B = 1$:** $I \approx 1 \ll 295$ → **severely memory-bandwidth bound**. Reading weights from HBM takes ~295× longer than computing the math. Batching up to $B \approx 295$ tokens (or using speculative decoding / quantization) costs almost the same wall-clock latency!
- **Prefill / Training ($B = \text{batch} \times \text{seq\_len} \gg 295$):** $I \gg 295$ → **compute bound**.

### Elementwise Ops, Normalization & Kernel Fusion

An unfused `RMSNorm` or `SiLU(x) * y` has arithmetic intensity $I \approx 1\text{–}3\text{ FLOP/byte}$ — always memory-bound. Writing intermediate tensors back to HBM between ops wastes memory bandwidth:
- **Unfused:** `HBM → Op1 → HBM → Op2 → HBM → Op3 → HBM` (6 HBM passes)
- **Fused (Triton / `torch.compile`):** `HBM → [Op1 → Op2 → Op3 in SRAM/registers] → HBM` (2 HBM passes, up to 3× faster)

---

## FlashAttention Internals: IO-Aware Tiling & Online Softmax

Standard attention $O = \text{softmax}(QK^\top / \sqrt{d}) V$ materializes the $N \times N$ score matrix $S$ and probability matrix $P$ in HBM, causing $O(N^2)$ HBM reads/writes despite $O(Nd)$ inputs.

**FlashAttention (Dao et al., 2022–2024)** keeps $S$ and $P$ entirely inside on-chip SRAM by tiling $Q$ into blocks of size $B_r \times d$ and $K, V$ into blocks of size $B_c \times d$, and computing exact softmax in a single pass using **online softmax**:

For a new block of scores $S^{(j)}$ alongside running row-max $m_{\text{old}}$, running denominator $\ell_{\text{old}}$, and unnormalized output accumulator $O_{\text{old}}$:

$$m_{\text{new}} = \max(m_{\text{old}},\; \text{rowmax}(S^{(j)}))$$

$$\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}} + \text{rowsum}\!\left(e^{S^{(j)} - m_{\text{new}}}\right)$$

$$O_{\text{new}} = \text{diag}\!\left(e^{m_{\text{old}} - m_{\text{new}}}\right) O_{\text{old}} + e^{S^{(j)} - m_{\text{new}}}\, V^{(j)}$$

After iterating over all $K, V$ blocks, divide once by $\ell_{\text{final}}$.

- **HBM IO complexity:** drops from $O(N^2 + Nd)$ to $O\!\left(\frac{N^2 d^2}{M}\right)$ where $M$ is SRAM size.
- **Backward pass:** instead of storing the $O(N^2)$ attention matrix for backprop, FlashAttention stores only the $O(N)$ log-sum-exp vector $L_i = m_i + \log \ell_i$ and **recomputes** attention tiles on the fly in SRAM (faster than reading $N \times N$ from HBM!).
- **FlashAttention-2 & 3:** FA-2 parallelizes across sequence length and switches loop order (outer loop over $Q$ blocks, inner loop over $K/V$) to eliminate non-matmul FLOPs and shared-memory synchronization. FA-3 exploits Hopper TMA warp specialization, asynchronous GEMM/softmax overlapping, and FP8 incoherent processing.

---

## Floating-Point Formats & Low-Precision Numerics

Training stability and throughput depend directly on exponent range vs. mantissa precision:

| Format | Bits | Exponent (Range) | Mantissa (Precision) | Primary Use |
|---|---|---|---|---|
| **FP32** | 32 | 8 bits ($\pm 3.4 \times 10^{38}$) | 23 bits | Master weights, optimizer states, matmul accumulators, softmax/norms |
| **TF32** | 19 | 8 bits | 10 bits | Default Tensor Core math for FP32 inputs |
| **BF16** | 16 | 8 bits (same as FP32!) | 7 bits | Standard LLM training activations/weights — no loss scaling needed |
| **FP16** | 16 | 5 bits ($\pm 65504$) | 10 bits | Inference; training requires dynamic loss scaling to avoid underflow |
| **FP8 (E4M3)** | 8 | 4 bits ($\pm 448$) | 3 bits | Forward activations & weights (higher precision) |
| **FP8 (E5M2)** | 8 | 5 bits ($\pm 57344$) | 2 bits | Backward gradients (wider dynamic range) |
| **NVFP4 / MXFP4** | 4 | 2 bits | 1 bit + shared micro-scale | Inference & next-gen Blackwell training |

### Practical Low-Precision Training Rules

1. **Always accumulate matmuls in FP32:** Tensor Cores multiply BF16/FP8 operands but accumulate inner products in FP32 registers so small terms are not swallowed ("swamping").
2. **FP32 master weights (or stochastic rounding):** when a weight update $\eta g \approx 10^{-5}$ is added to a BF16 weight $w \approx 1.0$, BF16 spacing at $1.0$ is $2^{-7} \approx 7.8 \times 10^{-3}$ — the update rounds completely to zero! Maintaining FP32 master weights (or applying stochastic rounding to BF16 weights) is mandatory.
3. **Fine-grained FP8 scaling (DeepSeek-V3 recipe):** per-tensor FP8 scaling fails when a single activation outlier inflates the scale factor for the whole tensor, crushing all other values to zero. Scaling in fine-grained blocks ($1 \times 128$ activation tiles and $128 \times 128$ weight blocks) with FP32 promotion during accumulation eliminates this bottleneck and matches BF16 loss curves.

---

## Measuring Efficiency: FLOPs Accounting & MFU

For a dense decoder-only Transformer with $N$ non-embedding parameters, $L$ layers, hidden dim $d$, and sequence length $S$:
- **Forward pass FLOPs per token:** $\approx 2N + 2 L S d$ (the $2N$ term is projections/FFN; $2LSd$ is attention $QK^\top$ and $PV$; for $S \ll 6d$, $2N$ dominates).
- **Training step FLOPs per token (forward + backward):** backward requires $2\times$ forward FLOPs (gradient w.r.t. activations + gradient w.r.t. weights), giving the classic **$C \approx 6ND$** rule ($8ND$ with full activation checkpointing, though MFU conventionally counts only the required $6ND$).

**Model FLOPs Utilization (MFU):**

$$\text{MFU} = \frac{\text{Observed tokens/sec} \times (6N + 12 L S d)}{\text{Num GPUs} \times F_{\text{peak}}}$$

- **Healthy frontier range:** 35–55% MFU for dense LLMs on H100/B200 clusters (lower for sparse MoEs due to All-to-All communication).
- **Diagnosis checklist when MFU is low:** check kernel launch overhead (use CUDA Graphs / `torch.compile`), inspect PyTorch Profiler / Nsight Systems traces for exposed communication bubbles, verify matmul dimensions are multiples of 64/128 (Tensor Core tile alignment), and confirm data loading is asynchronous and pinned.

---

## Writing Custom Kernels: Triton & Compilers

Frontier engineers rarely start with hand-tuned raw CUDA PTX unless squeezing the last 10% on new hardware; the standard progression is:
1. **`torch.compile` (TorchInductor):** automatic graph capture + Triton codegen for pointwise/reduction fusion.
2. **Triton / Pallas:** Python-embedded block-level programming where you manage **program IDs, tile sizes (`BLOCK_SIZE`), SRAM tiling, and memory coalescing**, while the compiler handles warp scheduling, shared-memory bank conflicts, and register allocation.
3. **CUDA / CUTLASS / CuTe:** full warp-group (`WGMMA`), TMA, and shared-memory swizzling control when Triton cannot hit hardware peak.

---

## Resources

### Primary Courses & Playbooks (All Free)

**How to Scale Your Model (JAX Scaling Book)** — Austin et al. (Google DeepMind)
The definitive free systems reference on rooflines, accelerator hardware, FLOPs math, and scaling.
- https://jax-ml.github.io/scaling-book/

**Stanford CS336 — Language Modeling from Scratch (Systems & Kernels Modules)**
Lectures and hands-on Triton/benchmarking assignments on GPU architecture, FlashAttention, and mixed precision.
- https://stanford-cs336.github.io/

**GPU-Mode Lectures**
Open community lecture series by top PyTorch, Triton, and CUDA engineers (CUDA fundamentals, profiling, FlashAttention, FP8, `torch.compile`).
- https://github.com/gpu-mode/lectures

**Triton Official Tutorials**
Hands-on Python kernels: vector add, fused softmax, tiled matmul, and fused FlashAttention.
- https://triton-lang.org/main/getting-started/tutorials/

### Key Papers (All Free)

- FlashAttention — Dao et al., 2022: https://arxiv.org/abs/2205.14135
- FlashAttention-2 — Dao, 2023: https://arxiv.org/abs/2307.08691
- FlashAttention-3 — Shah et al., 2024: https://arxiv.org/abs/2407.08608
- DeepSeek-V3 Technical Report (Section 3.3: Fine-Grained FP8 Training) — DeepSeek-AI, 2024: https://arxiv.org/abs/2412.19437
- PaLM (Appendix B: MFU definition) — Chowdhery et al., 2022: https://arxiv.org/abs/2204.02311

### Key Topics to Master (in order)

1. GPU/TPU memory hierarchy — HBM vs. L2 vs. SRAM vs. registers, warps, coalescing, occupancy
2. Roofline model — arithmetic intensity, ridge point, why prefill is compute-bound and decode is memory-bound
3. Kernel fusion — eliminating HBM round-trips for norms, activations, and RoPE
4. FlashAttention internals — tiling, online softmax recurrence, $O(N)$ backward recomputation
5. Floating-point numerics — FP32 vs. BF16 vs. FP16 vs. FP8 (E4M3/E5M2), master weights, blockwise scaling
6. FLOPs accounting & MFU — $6ND$ formula, profiling with PyTorch Profiler / Nsight Systems
7. Practical kernel authoring — writing and benchmarking fused Triton kernels against `torch.compile`
