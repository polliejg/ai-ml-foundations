# Distributed Training & Inference Systems

## Overview

A single GPU cannot hold the weights, gradients, optimizer states, and activations of a frontier model — nor can it complete a $10^{25}$ FLOP training run in less than decades. Frontier AI systems therefore partition models, data, sequences, and experts across thousands of accelerators while keeping communication overhead hidden behind compute. Equally critical is **inference serving**: serving millions of concurrent users at low latency and cost requires specialized KV-cache memory management and disaggregated scheduling.

---

## Memory Accounting: Where Does GPU VRAM Go?

For a dense model with $N$ parameters trained in BF16 with FP32 AdamW:

| Component | Precision | Memory per Parameter | Total for 70B Model |
|---|---|---|---|
| Model parameters (BF16) | 2 bytes | $2N$ | 140 GB |
| Gradients (BF16 / FP32) | 2–4 bytes | $2N\text{–}4N$ | 140–280 GB |
| Master weights (FP32) | 4 bytes | $4N$ | 280 GB |
| AdamW 1st & 2nd moments ($m, v$ in FP32) | 8 bytes | $8N$ | 560 GB |
| **Static Total (no activations)** | — | **$16N\text{–}18N$ bytes** | **~1.12–1.26 TB** |

**Activation memory** (stored during forward pass for backprop) scales with batch size $B$, sequence length $S$, layers $L$, and hidden dimension $d$:

$$M_{\text{act}} \approx L \cdot B \cdot S \cdot d \cdot \left(34 + \frac{5\, n_h\, S}{d}\right) \text{ bytes} \quad \text{(standard attention, BF16)}$$

With FlashAttention (no $O(S^2)$ attention matrix stored) and **selective activation checkpointing** (recomputing cheap ops like norms/activations/attention while keeping expensive matmul inputs), activation memory drops dramatically at a modest ~15–33% compute overhead.

---

## Collective Communication Primitives

Distributed training is built on five collective operations over $P$ ranks, transferring a message of size $M$ bytes across a link of bandwidth $W$ (latency $\alpha$):

```mermaid
graph LR
    subgraph Collectives["Core Distributed Collectives (P ranks, tensor size M)"]
        direction TB
        AR["AllReduce = ReduceScatter + AllGather\nData moved/rank: 2·(P−1)/P · M"]
        RS["ReduceScatter\nSum across ranks, each keeps 1/P shard\nData moved/rank: (P−1)/P · M"]
        AG["AllGather\nGather 1/P shards into full M tensor\nData moved/rank: (P−1)/P · M"]
        A2A["AllToAll\nPersonalized scatter/gather (MoE routing)\nData moved/rank: (P−1)/P · M"]
    end
```

- **Ring AllReduce:** decomposes into a `ReduceScatter` followed by an `AllGather`. Bandwidth cost per rank is $\approx 2M\frac{P-1}{P} / W$ — **independent of $P$** for large messages (bandwidth-optimal), while latency scales as $2(P-1)\alpha$ (tree algorithms cut latency to $O(\log P)$ for small messages).
- **Hardware Topology Hierarchy:**
  - **Intra-node (NVLink / NVSwitch):** ~900 GB/s bidirectional per H100 (1,800 GB/s on Blackwell NVL72). Used for high-frequency collectives (Tensor Parallelism, Expert Parallelism).
  - **Inter-node (InfiniBand / RoCE):** ~50 GB/s per GPU (400 Gb/s NIC). ~18× slower than NVLink. Used for low-frequency collectives (Data/FSDP and Pipeline Parallelism).

---

## 5D Parallelism for Frontier Training

Modern frontier training stacks five complementary parallelism dimensions:

```mermaid
graph TD
    Cluster["GPU Cluster (e.g., 8,192 GPUs)"]
    Cluster --> DP["Data / FSDP (DP)\nShard batch + optimizer/weights\nInter-node InfiniBand"]
    Cluster --> PP["Pipeline Parallelism (PP)\nSplit layers into stages\nPoint-to-point between nodes"]
    Cluster --> TP["Tensor & Sequence Parallelism (TP/SP)\nSplit weight matrices within layer\nIntra-node NVLink (≤ 8 GPUs)"]
    Cluster --> CP["Context Parallelism (CP)\nSplit long sequence across ranks\nRing / Ulysses Attention"]
    Cluster --> EP["Expert Parallelism (EP)\nPlace MoE experts on distinct ranks\nAllToAll token dispatch"]
```

### 1. Data Parallelism (DDP), ZeRO & FSDP

- **DDP:** replicates full model + optimizer states on every GPU, splits mini-batch across $P$ ranks, runs `AllReduce` on gradients during backward pass. Simple, but wastes $16N$ bytes per GPU.
- **ZeRO (Rajbhandari et al., 2020) / PyTorch FSDP:** eliminates replication by sharding across DP ranks:
  - **ZeRO-1:** shards optimizer states ($4N + 12N/P$ bytes/GPU). Same communication volume as DDP.
  - **ZeRO-2:** shards optimizer states + gradients ($2N + 14N/P$ bytes/GPU). Uses `ReduceScatter` for grads + `AllGather` for updated params. Same communication volume as DDP!
  - **ZeRO-3 / FSDP:** shards parameters, gradients, *and* optimizer states ($16N/P$ bytes/GPU). Prefetches each layer's weights via `AllGather` just before forward/backward and frees them immediately after, using $1.5\times$ DDP communication volume — completely hidden if compute time per layer exceeds `AllGather` time.

### 2. Tensor Parallelism (TP) & Sequence Parallelism (SP)

**Megatron-LM TP** splits each MLP and Attention block across $T$ GPUs with only **two `AllReduce` calls per Transformer layer** (one after attention, one after MLP):
- **Column-Parallel Linear ($W_1 = [W_1^{(1)}, W_1^{(2)}]$):** each GPU computes $Y^{(i)} = X W_1^{(i)}$ and applies the elementwise nonlinearity $\sigma(Y^{(i)})$ independently (no sync needed!).
- **Row-Parallel Linear ($W_2 = \begin{bmatrix} W_2^{(1)} \\ W_2^{(2)} \end{bmatrix}$):** each GPU computes partial output $Y^{(i)} W_2^{(i)}$, then one `AllReduce` sums partial outputs.

**Sequence Parallelism (SP):** in layers outside the matmuls (RMSNorm, Dropout, residual add), activations are duplicated across TP ranks. SP replaces the `AllReduce` with `ReduceScatter` (sharding activations along the sequence dimension across TP ranks) and `AllGather` before the next column-parallel layer — **zero extra communication** and $T\times$ lower activation memory.

*Rule of thumb:* keep $T \leq 8$ (strictly inside an NVLink node), because TP communicates on the critical path of every layer.

### 3. Pipeline Parallelism (PP)

Splits the $L$ layers into $P_{\text{pp}}$ sequential stages across nodes. Point-to-point send/recv of activations between stages uses tiny bandwidth, but naive pipelining leaves GPUs idle (**pipeline bubble**).

- **Microbatching ($M$ microbatches):** breaks each batch into $M$ slices so stages execute concurrently.
- **GPipe:** all forwards, then all backwards. Bubble fraction: $\frac{P_{\text{pp}} - 1}{M + P_{\text{pp}} - 1}$. Stores activations for all $M$ microbatches.
- **1F1B (One-Forward-One-Backward):** schedules backward passes as soon as a microbatch finishes the last stage. Same bubble fraction, but peak activation memory drops from $O(M)$ to $O(P_{\text{pp}})$.
- **Interleaved 1F1B & DualPipe / ZeroBubble:** assigns $v$ non-contiguous chunks per GPU (cutting bubble by $v\times$) or splits backward into activation-gradient ($B_x$) and weight-gradient ($B_w$) passes to fill remaining bubbles nearly to zero.

### 4. Context Parallelism (CP)

At 128K–1M+ token contexts, activations for a single sequence exceed one GPU's memory. CP shards the sequence dimension across $C$ GPUs:
- **Ring Attention:** each rank holds local $Q_i$ and passes $K_j, V_j$ blocks around a ring while computing FlashAttention tiles, overlapping P2P transfer with attention compute. Causal masking requires load-balanced zig-zag sharding (pairing early and late chunks on each rank) so every GPU does equal FLOPs.
- **DeepSpeed Ulysses:** uses `AllToAll` to transpose from sequence-sharded to head-sharded layout, runs standard local FlashAttention, then transposes back.

### 5. Expert Parallelism (EP)

For MoE models with $E$ experts, EP places $E / P_{\text{ep}}$ experts on each GPU. A token router computes assignments, dispatches tokens via **`AllToAll`**, executes local grouped GEMMs, and returns outputs via a second **`AllToAll`**. Balancing tokens per expert is critical because straggler GPUs stall the entire cluster.

---

## Frontier Inference Serving Systems

Inference has two fundamentally different phases with opposing hardware bottlenecks:

| Phase | Computation | Bottleneck | Primary Metric |
|---|---|---|---|
| **Prefill** | Process all $S_{\text{prompt}}$ prompt tokens in parallel | **Compute-bound** (large GEMMs) | **TTFT** (Time to First Token) |
| **Decode** | Generate 1 token at a time per active request | **Memory-bandwidth-bound** (reading weights + KV cache) | **TPOT / ITL** (Time Per Output Token) & **Throughput (tok/s/GPU)** |

### Exact KV Cache Memory Math

For a Transformer with $L$ layers, $n_{\text{kv}}$ KV heads (GQA), head dimension $d_h$, precision $b$ bytes (2 for BF16, 1 for FP8), sequence length $S$, and batch size $B$:

$$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b \cdot S \cdot B$$

*Example (Llama-3 70B: $L=80$, $n_{\text{kv}}=8$, $d_h=128$, BF16 $b=2$):*
- Per token: $2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ bytes} \approx \mathbf{320\text{ KB/token}}$.
- At $S = 128\text{K}$ context, **a single request's KV cache is ~41 GB**!

### Core Serving Innovations

1. **Continuous (Iteration-Level) Batching (Orca):** instead of waiting for the longest sequence in a static batch to finish before accepting new requests, the scheduler inserts new requests and evicts completed ones at every decode step — improving throughput by 5–20×.
2. **PagedAttention (vLLM):** static pre-allocation of contiguous `max_seq_len` buffers wastes 60–80% of VRAM to fragmentation. PagedAttention partitions KV caches into fixed-size non-contiguous blocks (e.g., 16 tokens/block) indexed via a block table — eliminating fragmentation and enabling zero-copy **Prefix Caching** (RadixAttention in SGLang) across shared system prompts or multi-turn conversations.
3. **Chunked Prefill & Disaggregated Prefill/Decode:** long prefills block co-located decode requests, spiking TPOT latency. **Chunked prefill** slices long prompts into fixed token budgets interleaved with decode steps; **disaggregated serving** (DistServe, Splitwise, SGLang/vLLM disaggregation) runs prefill and decode on separate GPU pools (e.g., high-compute pool for prefill, high-memory-bandwidth pool for decode) and streams KV caches over RDMA/NVLink.
4. **Speculative Decoding & Multi-Token Prediction (MTP):** increases arithmetic intensity during decode by verifying $\gamma$ draft tokens in one target forward pass (see [Frontier Research](frontier-research.md)).

---

## Resources

### Primary Guides & Courses (All Free)

**The Ultra-Scale Playbook: Training LLMs on GPU Clusters** — Hugging Face (Nouamane Tazi et al.)
The clearest free engineering book on 5D parallelism, memory profiling, and overlapping communication.
- https://huggingface.co/spaces/nanotron/ultrascale-playbook

**How to Scale Your Model (JAX Scaling Book)** — Austin et al. (Google DeepMind)
Rigorous mathematical derivations of collective costs, communication-bound vs. compute-bound regimes, FSDP/TP/PP rooflines, and serving math.
- https://jax-ml.github.io/scaling-book/

**Stanford CS336 — Distributed Training & Inference Modules**
- https://stanford-cs336.github.io/

### Key Papers (All Free)

- ZeRO — Rajbhandari et al., 2020: https://arxiv.org/abs/1910.02054
- Megatron-LM (Tensor & Sequence Parallelism) — Shoeybi et al., 2019 & Korthikanti et al., 2022: https://arxiv.org/abs/1909.08053 | https://arxiv.org/abs/2205.05198
- Ring Attention — Liu et al., 2023: https://arxiv.org/abs/2310.01889
- vLLM / PagedAttention — Kwon et al., 2023: https://arxiv.org/abs/2309.06180
- DistServe (Disaggregated Prefill/Decode) — Zhong et al., 2024: https://arxiv.org/abs/2401.09670
- SGLang / RadixAttention — Zheng et al., 2024: https://arxiv.org/abs/2312.07104

### Key Topics to Master (in order)

1. Static & activation memory accounting ($16N$ bytes for AdamW + activation checkpointing tradeoffs)
2. Collectives & bandwidth math — `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, NVLink vs. InfiniBand
3. DDP vs. ZeRO-1/2/3 & FSDP — memory savings, communication volume, prefetch overlapping
4. Megatron Tensor & Sequence Parallelism — column/row parallel linear layers, why TP stays intra-node
5. Pipeline Parallelism — GPipe vs. 1F1B vs. interleaved/ZeroBubble schedules
6. Context & Expert Parallelism — Ring Attention zig-zag load balancing, MoE `AllToAll` dispatch
7. Inference physics — prefill vs. decode rooflines, exact KV cache sizing formula
8. Production serving — continuous batching, PagedAttention, prefix caching, disaggregated prefill/decode
