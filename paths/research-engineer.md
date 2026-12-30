# Research Engineer & ML Systems Path

**Goal:** Build deep systems mastery, GPU kernel engineering skill, distributed training intuition, and full-stack ML implementation ability for large-scale training and inference.

**Assumed background:** Solid Python/PyTorch proficiency, comfort with standard deep learning math ([Practitioner Path](practitioner.md)), and foundational computer architecture / OS concepts (caches, threads, virtual memory, networking).

> **Why this path exists:** Modern AI capability is co-determined by algorithms and systems. Turning research ideas into high-MFU distributed runs, writing custom Triton/CUDA kernels, and building fast inference and async RL engines requires treating hardware physics and distributed systems as first-class disciplines.

---

## Stage 1: Modern LLM Engineering From Scratch

Before optimizing models across clusters, own every tensor shape, dtype, and numerical quirk on a single GPU.

- **Study:** [Deep Learning](../topics/deep-learning.md) (modern Transformer block), [NLP](../topics/nlp.md), [Scaling & Training Dynamics](../topics/scaling-and-training-dynamics.md)
- **Primary Course (Free):** Stanford CS336 — *Language Modeling from Scratch* (Assignment 1): https://stanford-cs336.github.io/
- **Key Competencies:**
  - Implement byte-level BPE tokenization cleanly and efficiently
  - Build a Llama-3 / Qwen-style Transformer from scratch without `nn.Transformer`: Pre-RMSNorm, RoPE, QK-Norm, GQA, SwiGLU, tied/untied embeddings, KV caching
  - Implement AdamW + Muon, gradient clipping, WSD learning rate schedule, BF16 autocast with FP32 master weights, and full training telemetry (grad norms, activation RMS, tokens/sec, MFU)
- **Build Milestone:** **Capstone 1** in [Capstones](capstones.md).

---

## Stage 2: GPU Architecture, Profiling & Custom Kernels (Triton / CUDA)

Learn to read hardware traces and eliminate memory bottlenecks systematically.

- **Topic Page:** [ML Systems & Hardware](../topics/ml-systems-and-hardware.md)
- **Primary Resources (Free):**
  - *How to Scale Your Model* (JAX Scaling Book — Roofline & Accelerator Hardware chapters): https://jax-ml.github.io/scaling-book/
  - GPU-Mode Lectures (CUDA, Triton, Profiling, `torch.compile`, FP8): https://github.com/gpu-mode/lectures
  - Triton Official Tutorials: https://triton-lang.org/main/getting-started/tutorials/
  - Stanford CS336 (Assignment 2 — Systems & Benchmarking): https://stanford-cs336.github.io/
- **Key Competencies:**
  - Derive arithmetic intensity and roofline time for any layer (linear, attention, RMSNorm, SwiGLU, cross-entropy)
  - Profile real runs using **PyTorch Profiler** and **NVIDIA Nsight Systems (`nsys`)** to separate compute time, memory stalls, kernel launch overhead, and communication bubbles
  - Write and autotune custom **Triton** kernels: fused RMSNorm + residual, fused cross-entropy (avoiding materializing full `[B*S, V]` FP32 logit tensors), and a tiled **FlashAttention** forward + backward pass
  - Understand `torch.compile` (TorchDynamo graph breaks, TorchInductor codegen, CUDA Graphs)
  - Understand BF16 vs. FP8 (E4M3/E5M2) blockwise scaling and FP32 accumulation
- **Build Milestone:** **Capstone 2** (Custom Triton FlashAttention & Fused Kernels) in [Capstones](capstones.md).

---

## Stage 3: Distributed Training & 5D Parallelism

Scale training cleanly from 1 GPU to multi-node clusters while maximizing MFU.

- **Topic Page:** [Distributed Training & Inference](../topics/distributed-training-and-inference.md)
- **Primary Resources (Free):**
  - *The Ultra-Scale Playbook* (Hugging Face): https://huggingface.co/spaces/nanotron/ultrascale-playbook
  - *How to Scale Your Model* (Collectives, FSDP, TP, PP, Communication Roofline): https://jax-ml.github.io/scaling-book/
  - PyTorch `TorchTitan` reference codebase: https://github.com/pytorch/torchtitan
- **Key Competencies:**
  - Calculate exact memory footprints ($16N$ static + activation memory) and choose optimal activation checkpointing granularity
  - Compute exact collective communication times for `AllReduce`, `ReduceScatter`, `AllGather`, and `AllToAll` across NVLink vs. InfiniBand
  - Implement **DDP**, **ZeRO-1/2 / FSDP**, and **Megatron Tensor + Sequence Parallelism** from raw `torch.distributed` primitives (`all_reduce`, `reduce_scatter_tensor`, `all_gather_into_tensor`)
  - Understand **Pipeline Parallelism** (1F1B, interleaved 1F1B, ZeroBubble), **Context Parallelism** (Ring Attention zig-zag load balancing), and **Expert Parallelism** (MoE `AllToAll` & dropless grouped GEMMs)
  - Overlap communication with compute (async `AllGather` prefetching, bucketing, backward gradient hooks) and debug NCCL hangs / stragglers
- **Build Milestone:** **Capstone 4** (Distributed FSDP / Tensor Parallelism from raw collectives) in [Capstones](capstones.md).

---

## Stage 4: High-Throughput Inference Serving & Quantization

Inference efficiency directly governs latency, serving economics, and test-time compute capacity.

- **Topic Pages:** [Distributed Training & Inference](../topics/distributed-training-and-inference.md) and [Frontier Research](../topics/frontier-research.md)
- **Primary Codebases & Papers (Free):**
  - vLLM (PagedAttention): https://github.com/vllm-project/vllm | https://arxiv.org/abs/2309.06180
  - SGLang (RadixAttention & Disaggregation): https://github.com/sgl-project/sglang | https://arxiv.org/abs/2312.07104
  - DistServe (Disaggregated Prefill/Decode): https://arxiv.org/abs/2401.09670
  - Speculative Decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
- **Key Competencies:**
  - Model TTFT (prefill compute-bound) vs. TPOT/ITL (decode memory-bandwidth-bound) and compute maximum concurrent batch size from VRAM and KV-cache size
  - Implement continuous batching, KV-cache paging / prefix caching, and mathematically exact speculative decoding
  - Apply and benchmark quantization (AWQ, GPTQ, FP8 KV caches, rotated/vector KV compression) with rigorous perplexity & downstream eval checks

---

## Stage 5: Post-Training & Async RL Infrastructure

Modern post-training systems combine high-throughput rollout engines with distributed training loops.

- **Topic Pages:** [Post-Training, RLVR & Agents](../topics/post-training-and-rlvr.md) and [Evals, Interpretability & Safety](../topics/evals-interpretability-and-safety.md)
- **Primary Codebases & References (Free):**
  - `veRL`: https://github.com/volcengine/verl
  - `OpenRLHF`: https://github.com/OpenRLHF/OpenRLHF
  - *RLHF Book*: https://rlhfbook.com/
- **Key Competencies:**
  - Architect hybrid inference + training loops (syncing weights from FSDP/Megatron training ranks to vLLM/SGLang rollout engines)
  - Handle async off-policy staleness, long-tail trajectory stragglers, and observation-token masking for multi-turn tool use
  - Build fast, deterministic, isolated verification sandboxes (code/math/bash containers) and statistically sound evaluation harnesses (Pass@k, paired bootstrap)
- **Build Milestone:** **Capstone 5** (GRPO/RLVR trainer + verifier harness) in [Capstones](capstones.md).

---

## Recommended Study Timeline (~24–32 Weeks)

| Phase | Focus | Deliverable |
|---|---|---|
| Weeks 1–5 | Stage 1 — Modern LLM from scratch | Capstone 1 (Tokenizer + Llama-3 Transformer + WSD pretrain) |
| Weeks 6–11 | Stage 2 — GPU Roofline, Profiling & Triton | Capstone 2 (Fused Triton kernels + FlashAttention + `nsys` report) |
| Weeks 12–17 | Stage 3 — 5D Distributed Training | Capstone 4 (FSDP/ZeRO + TP from `torch.distributed`, MFU benchmark) |
| Weeks 18–22 | Stage 4 — Inference Serving & Quantization | Speculative decoding + KV-cache benchmark / vLLM or SGLang contribution |
| Weeks 23–28 | Stage 5 — Post-Training & Async RL Infra | Capstone 5 (GRPO/RLVR trainer + verifiable sandbox) |
| Weeks 29–32 | Synthesis & Open-Source Work | Capstone 6 (Reproduction, speedrun, or open-source PR) |

---

## Core Engineering Competencies to Verify

You have mastered this path when you can reliably execute four things from scratch:

1. **Clean ML Implementation:** write multi-head GQA with RoPE and KV cache, exact attention masking, a BPE merge loop, or a numerically stable cross-entropy/GRPO loss bug-free in raw PyTorch/NumPy.
2. **Debugging Broken Training Runs:** diagnose subtle bugs rapidly (missing `zero_grad`, wrong causal mask sign, FP16 overflow in softmax, unmasked prompt tokens in SFT or observation tokens in RL, gradient accumulation scaling errors, rank-0 deadlocks in DDP).
3. **Back-of-the-Envelope Systems Math:** given a 70B model and 64 H100s, calculate exact memory per GPU, select FSDP vs. TP vs. PP topology, compute KV cache capacity at 128K context, and identify the roofline bottleneck.
4. **Reproducible Verification:** back every kernel or distributed optimization with numerical-equivalence unit tests, profiling traces, and wall-clock MFU measurements.
