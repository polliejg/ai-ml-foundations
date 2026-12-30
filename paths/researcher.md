# Researcher Path

**Goal:** Build the mathematical depth, empirical research discipline, systems literacy, and experimental rigor required to engage with and contribute to modern AI research.

**Assumed background:** Solid mastery of the [Practitioner Path](practitioner.md) — matrix calculus, convex optimization, probability, statistics, information theory, and building a modern Transformer from scratch in PyTorch or JAX.

> **Why this path looks different from a classical pure-math PhD syllabus:** Modern AI research is an **empirical science** conducted at scale on real hardware. Pure math (measure theory, smooth manifolds) is valuable for specific theory subfields, so it is provided below as an *Optional Theoretical Foundations Deep-Dive* — **not** as a multi-year gatekeeper before you learn scaling laws, $\mu$P, RLVR, systems physics, and controlled ablations.

---

## Core Research Pillars

### Module 1: Scaling Laws, $\mu$P & Pretraining Science

Large-scale pretraining cannot rely on trial-and-error hyperparameter tuning — it requires small-scale proxy experiments that extrapolate reliably.

- **Topic Page:** [Scaling Laws & Training Dynamics](../topics/scaling-and-training-dynamics.md)
- **Primary Course (Free):** Stanford CS336 — *Language Modeling from Scratch* (Architectures, Scaling Laws, and Data modules): https://stanford-cs336.github.io/
- **Core Papers:** Chinchilla (Hoffmann et al., 2022), $\mu$P (Yang et al., 2022), Llama 3 Technical Report (2024), DeepSeek-V3 Technical Report (2024), FineWeb / DCLM (2024), Muon (Jordan et al., 2024)
- **Key Competencies:**
  - Fit isoFLOP scaling curves and extrapolate compute-optimal vs. inference-optimal $(N^*, D^*)$
  - Implement $\mu$P parameterization and run a **Coordinate Check** verifying width-invariant activation and update norms
  - Diagnose loss spikes, gradient norm explosions, and attention entropy collapse (QK-Norm, Z-loss, residual scaling, WSD schedules)
  - Understand pretraining data curation (MinHash/LSH dedup, model-based filtering, data mixing, mid-training annealing)
- **Build Milestone:** Complete **Capstone 3** (IsoFLOP Scaling Study + $\mu$P Verification) in [Capstones](capstones.md).

### Module 2: Hardware & Systems Literacy

Even theory-focused researchers must understand hardware constraints — an algorithm with 2× fewer FLOPs that destroys GPU memory locality or introduces `AllToAll` stalls will lose in wall-clock time.

- **Topic Pages:** [ML Systems & Hardware](../topics/ml-systems-and-hardware.md) and [Distributed Training & Inference](../topics/distributed-training-and-inference.md)
- **Primary Texts (Free):**
  - *How to Scale Your Model* (JAX Scaling Book): https://jax-ml.github.io/scaling-book/
  - *The Ultra-Scale Playbook* (Hugging Face): https://huggingface.co/spaces/nanotron/ultrascale-playbook
- **Key Competencies:**
  - Compute exact arithmetic intensity and roofline bounds for attention, dense FFNs, and MoEs
  - Calculate static training memory ($16N$ bytes), KV-cache memory ($2 L n_{\text{kv}} d_h b S B$), and MFU from first principles
  - Understand FlashAttention online softmax tiling, FP8 blockwise scaling, and when FSDP / TP / PP / CP / EP are communication-bound

### Module 3: Post-Training, RLVR & Reasoning

Post-training and verifiable-reward RL are the primary drivers of modern reasoning, coding, and agentic capabilities.

- **Topic Pages:** [Reinforcement Learning](../topics/reinforcement-learning.md) and [Post-Training, RLVR & Agents](../topics/post-training-and-rlvr.md)
- **Primary Text (Free):** *RLHF Book* (Nathan Lambert): https://rlhfbook.com/
- **Core Papers:** InstructGPT (2022), DPO (2023), DeepSeekMath / GRPO (2024), DeepSeek-R1 (2025), RLOO (2024), Dr. GRPO (2025), DAPO (2025)
- **Key Competencies:**
  - Derive DPO, GRPO, RLOO, and Schulman's unbiased $k_3$ KL estimator from first principles
  - Explain why PRMs/MCTS struggled to scale relative to RLVR on long serialized CoT
  - Diagnose RL failure modes: entropy collapse, length/variance bias in GRPO, zero-gradient batches, off-policy staleness, and verifier reward hacking
  - Design multi-turn agentic RL loops with strict observation-token masking
- **Build Milestone:** Complete **Capstone 5** (GRPO / RLVR Reasoning Trainer from scratch) in [Capstones](capstones.md).

### Module 4: Empirical Research Craft & Evaluation Science

Good research depends on separating real signal from experimental noise: given a noisy benchmark curve, an unexpected loss spike, or a surprising ablation, know what hypothesis to test next.

- **Topic Pages:** [Evals, Interpretability & Safety](../topics/evals-interpretability-and-safety.md) and [Statistics](../topics/statistics.md)
- **Primary Reference (Free):** *Adding Error Bars to Evals* (Evan Miller, 2024): https://arxiv.org/abs/2411.00640
- **Key Competencies:**
  - Compute unbiased $\widehat{\text{pass}@k}$ and paired bootstrap / McNemar confidence intervals to separate real gains from benchmark noise
  - Design **controlled, isoFLOP-matched ablations** (changing one variable at a time while holding compute, data order, and parameter/activation budgets fixed)
  - Identify confounds: data contamination, style/verbosity bias in LLM judges, mismatched learning rates across baseline vs. new architecture
  - Practice fast scientific iteration: validate ideas on 10M–300M proxy runs before scaling up

---

## Module 5: Specialization Tracks (Pick 1–2 Deep Dives)

Go deep into one or two specializations and produce an original public reproduction or ablation (**Capstone 6** in [Capstones](capstones.md)):

| Track | Core Topics & Papers | Key Free Resources |
|---|---|---|
| **A. Pretraining, Architectures & Optimizers** | MLA, aux-loss-free MoE, hybrid SSMs (Mamba-2, Gated DeltaNet), Muon/SOAP, synthetic data & data mixing | [Frontier Research](../topics/frontier-research.md), `modded-nanogpt` speedrun repo, DeepSeek-V3 report |
| **B. Post-Training, Reasoning & Agents** | RLVR at scale, async RL infra, multi-turn coding/computer-use environments, verifier synthesis, test-time compute scaling | [Post-Training & RLVR](../topics/post-training-and-rlvr.md), `veRL` / `OpenRLHF`, DeepSeek-R1 & DAPO papers |
| **C. Generative, Video & Multimodal** | Score SDEs, Flow Matching / Rectified Flows, DiT / MMDiT, native early-fusion multimodal, 3D video VAEs, discrete audio/image tokenizers | [Generative & Multimodal](../topics/generative-and-multimodal.md), MIT 6.S184 (`diffusion.csail.mit.edu`), Transfusion & SD3 papers |
| **D. Interpretability & Safety** | Superposition, TopK/JumpReLU SAEs, activation & attribution patching, circuit tracing, scalable oversight, weak-to-strong generalization, red-teaming | [Evals, Interpretability & Safety](../topics/evals-interpretability-and-safety.md), ARENA 3.0 (`arena.education`), `transformer-circuits.pub` |

---

## Optional Deep-Dive: Theoretical Foundations (For Theory-Track Researchers)

If you are targeting **ML Theory, Optimization Theory, Statistical Learning Theory, or Generative SDE Theory**, build full proof-writing depth using these **strictly free, open-access graduate resources**:

### T1. Real Analysis & Measure-Theoretic Probability
- **Basic Analysis I & II** — Jiří Lebl (free open textbook): https://www.jirka.org/ra/
- **Probability: Theory and Examples (5th ed.)** — Rick Durrett (free official PDF): https://services.math.duke.edu/~rtd/PTE/PTE5_011119.pdf
- **Master:** metric completeness, Lebesgue dominated convergence, Radon-Nikodym theorem (rigorous conditional expectation & KL divergence), modes of convergence, martingales.

### T2. Functional Analysis & Kernel / NTK Theory
- **Measure, Integration & Real Analysis** (including Hilbert/Banach spaces) — Sheldon Axler (free open access via Springer): https://measure.axler.net/
- **Kernel Methods in Machine Learning** — Hofmann, Schölkopf, Smola (2008): https://arxiv.org/abs/math/0701907
- **Master:** Banach/Hilbert spaces, bounded operators, RKHS, Representer Theorem, NTK vs. feature-learning ($\mu$P) limits.

### T3. Statistical Learning Theory & High-Dimensional Probability
- **MIT 18.657 — Mathematics of Machine Learning**: https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/
- **Understanding Machine Learning: From Theory to Algorithms** — Shalev-Shwartz & Ben-David (free PDF): https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-draft.pdf
- **High-Dimensional Probability** — Roman Vershynin (free official PDF): https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.pdf
- **Master:** sub-Gaussian/sub-exponential concentration, Rademacher complexity, PAC-Bayes bounds, double descent, benign overfitting.

### T4. Advanced Optimization & Optimal Transport
- **MIT 6.253 — Convex Analysis and Optimization**: https://ocw.mit.edu/courses/6-253-convex-analysis-and-optimization-spring-2012/
- **Convex Optimization** — Boyd & Vandenberghe (complete, free PDF): https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
- **Introductory Lectures on Stochastic Optimization** — John Duchi (free Stanford notes): https://stanford.edu/~jduchi/PCMIConvex/Duchi16.pdf
- **Computational Optimal Transport** — Peyré & Cuturi (free preprint): https://arxiv.org/abs/1803.00567
- **Master:** mirror descent, non-convex SGD stationary-point bounds, variance reduction (SVRG), Wasserstein distances & Sinkhorn OT.

### T5. Stochastic Processes, Information Theory & Geometric Deep Learning
- **Markov Chains and Mixing Times** — Levin, Peres, Wilmer (free PDF): https://pages.uoregon.edu/dlevin/MARKOV/markovmixing.pdf
- **MIT 6.441 — Information Theory** + **Information Theory: From Coding to Learning** — Polyanskiy & Wu (free PDF): https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf
- **Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges** — Bronstein et al. (free preprint): https://arxiv.org/abs/2104.13478
- **Master:** Itô SDEs (for score-based diffusion), Markov mixing & spectral gaps, $f$-divergences & rate-distortion theory, group equivariance & natural gradients.

---

## Recommended Study Order

1. **Module 1 (Scaling Laws & $\mu$P)** + **Capstone 3** (4–6 weeks)
2. **Module 2 (Hardware & Systems Literacy)** + **Capstone 2 or 4** (4–6 weeks)
3. **Module 3 (Post-Training & RLVR)** + **Capstone 5** (4–6 weeks)
4. **Module 4 (Empirical Craft & Evals)** (continuous across all experiments)
5. **Module 5 (Specialization Deep Dive)** + **Capstone 6 (Public Reproduction & Novel Ablation)** (8–12 weeks)
6. **Optional Theoretical Foundations (T1–T5)** — pull in selectively based on your specialization (e.g., T5 SDEs for Generative/Flow Matching, T3 Concentration for Evals/Theory, T4 Optimization for Pretraining Optimizers).

---

## How to Read Papers Effectively

Do not read papers passively from abstract to conclusion:
1. **Before reading the method:** read the problem statement and design your own solution first. Compare where the authors' idea differs from yours.
2. **Audit the ablations & compute matching:** are baselines tuned with equal FLOPs, data, and learning-rate sweeps? Does the gain survive at larger scale?
3. **Reconstruct the core math & implement a minimal version:** if you cannot code a 50-line toy test of the paper's key claim (e.g., GRPO length bias, $\mu$P transfer, FlashAttention online softmax), you do not truly own the idea yet.
4. **Track primary venues & feeds:** arXiv `cs.LG`, `cs.CL`, `cs.AI`, `cs.DC` (for ML systems), plus major model technical reports and open-source training recipes (`modded-nanogpt`, `TorchTitan`, `veRL`, `vLLM`, `SGLang`).
