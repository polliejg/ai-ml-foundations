# Practitioner Path

**Goal:** Deepen mathematical understanding for a working ML practitioner — someone who can already implement models but wants to understand *why* they work, diagnose failures more effectively, and engage with research literature.

**Assumed background:** Comfortable with matrix multiplication, gradient descent, and probability distributions. Have trained neural networks and are familiar with standard terminology (loss function, overfitting, regularization, etc.).

---

## Priority Map

Not all math is equally useful for all practitioners. Focus based on your work:

| Domain | Highest Leverage Topics |
|---|---|
| Deep Learning / LLMs | Matrix calculus, [Deep Learning](../topics/deep-learning.md), [NLP](../topics/nlp.md), optimization (AdamW, WSD, Muon), information theory |
| ML Systems & Scaling | [ML Systems & Hardware](../topics/ml-systems-and-hardware.md) (roofline, Triton), [Distributed Training](../topics/distributed-training-and-inference.md) (FSDP, TP, KV cache) |
| Post-Training & RL | [Reinforcement Learning](../topics/reinforcement-learning.md), [Post-Training & RLVR](../topics/post-training-and-rlvr.md) (PPO, DPO, GRPO), KL penalties |
| Computer Vision & Generative | [Computer Vision](../topics/computer-vision.md), [Generative & Multimodal](../topics/generative-and-multimodal.md) (Flow Matching, DiT, SigLIP) |
| Classical ML / Tabular | [Traditional ML](../topics/machine-learning.md), statistics (bias-variance, regularization), optimization (duality, SVM) |

---

## Module 1: Matrix Calculus

If there is one topic that most practitioners are weakest on and that pays the highest return, it is matrix calculus. Understanding how to differentiate matrix/tensor expressions lets you derive model update rules, verify implementations, and extend existing architectures.

**Do:** MIT 18.S096 — Matrix Calculus for Machine Learning and Beyond (IAP 2023)
- https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/
- GitHub companion: https://github.com/mitmath/matrixcalc
- This course teaches the differential approach to matrix derivatives — cleaner than index notation and directly applicable to neural network derivations.

**Key competencies to develop:**
- Derive the gradient of ‖Xw − y‖² in matrix form from first principles
- Derive the backpropagation update for a fully connected layer
- Understand why Jacobians multiply (chain rule) when applying the multivariable chain rule
- Read expressions like ∂L/∂W ∈ ℝᵐˣⁿ and know what shape the gradient must be

---

## Module 2: Optimization — Beyond Gradient Descent

Most practitioners know Adam and have a rough idea of learning rate schedules. This module fills in the theory behind why these work and when they fail.

**Do:** MIT 6.079 — Introduction to Convex Optimization (complete course)
- https://ocw.mit.edu/courses/6-079-introduction-to-convex-optimization-fall-2009/

**Reference:** Convex Optimization — Boyd & Vandenberghe, Chapters 1–5, 9
- Free PDF: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf

**Key competencies:**
- Understand convexity, why it matters for optimization guarantees, and why neural networks are non-convex
- Know the convergence rate of gradient descent (O(1/t) for smooth convex, linear for strongly convex)
- Understand how condition number affects convergence — why ill-conditioned problems need preconditioning
- Understand duality and KKT conditions — be able to derive the SVM dual from the primal
- Understand Adam's per-parameter learning rates and why they help (and when they hurt)
- Know what the loss landscape of overparameterized networks looks like (saddle points, flat minima)

---

## Module 3: Probability and Generative Models

**Deepen with:** MIT RES.6-012 — Introduction to Probability (later chapters: conditional distributions, continuous distributions, derived distributions, limit theorems)
- https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/

**Reference:** Introduction to Probability — Bertsekas & Tsitsiklis, Chapters 3–9

**Key competencies:**
- Derive the ELBO from the evidence log p(x) using Jensen's inequality
- Understand the reparameterization trick and why it makes VAE training possible
- Understand the EM algorithm: E-step as computing the posterior over latent variables, M-step as maximizing the expected log-likelihood
- Compute KL(N(μ₁, Σ₁) ‖ N(μ₂, Σ₂)) in closed form
- Understand MCMC at the level of Metropolis-Hastings: what makes a valid proposal, why the chain converges to the target distribution

---

## Module 4: Statistics and Evaluation

A practitioner who cannot evaluate models rigorously cannot trust their results. This module covers the statistical tools for rigorous ML evaluation.

**Reference:** MIT 18.650 — Statistics for Applications
- https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/

**Key competencies:**
- Correctly compute and interpret confidence intervals for model performance metrics
- Know when a performance difference between models is statistically significant (and how to test it)
- Understand the multiple testing problem — why running 100 experiments and picking the best does not give reliable results
- Understand calibration: what it means for a model to be well-calibrated, how to measure it (reliability diagrams, ECE), and how to recalibrate (temperature scaling)
- Understand the bias-variance tradeoff at the level of the formal MSE decomposition

---

## Module 5: Information Theory

**Do:** Work through the information theory topic page: [Information Theory](../topics/information-theory.md)

**Reference:** Information Theory, Inference, and Learning Algorithms — David MacKay
- Free PDF: http://www.inference.org.uk/mackay/itila/book.html
- Part I (chapters 1–6) covers all the essential topics

**Key competencies:**
- Derive the cross-entropy loss as the negative log-likelihood of a categorical model
- Explain why the KL divergence in VAEs acts as a regularizer
- Understand the KL penalty in PPO/RLHF: what it prevents and why it's needed
- Explain the information bottleneck principle and why it provides a theory of representation learning
- Compute mutual information for simple discrete distributions

---

## Module 6: Linear Algebra — Advanced Topics

Go beyond the basics with topics directly relevant to modern deep learning.

**Reference:** MIT 18.065 — Matrix Methods in Data Analysis, Signal Processing, and Machine Learning
- https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/

**Reference:** Mathematics for Machine Learning (Deisenroth et al.) — Chapter 4 (Matrix Decompositions)

**Key competencies:**
- Understand PCA from the SVD perspective (not just the eigendecomposition of the covariance)
- Understand LoRA: low-rank approximation of weight matrices as a compression method
- Understand the condition number and its role in optimization difficulty
- Read and understand papers on neural tangent kernels (NTK) — requires understanding Gram matrices and kernel methods
- Understand the spectral analysis of attention matrices in transformers

---

## Module 7: Modern LLM & Systems Bridge

Before advancing to systems or research tracks, close the gap between textbook deep learning and modern LLM engineering:

- **Study:** [Deep Learning](../topics/deep-learning.md) (modern Pre-Norm/RMSNorm/SwiGLU/RoPE block), [NLP](../topics/nlp.md), [ML Systems & Hardware](../topics/ml-systems-and-hardware.md) (Roofline model, BF16 vs. FP32 master weights, FlashAttention basics)
- **Build Checkpoint:** Complete **Capstone 1** in [Capstones](capstones.md) — implement a byte-level BPE tokenizer and a modern Llama-style Transformer (RoPE, RMSNorm, SwiGLU, GQA, KV cache, AdamW + WSD schedule) from scratch in PyTorch and train it on a clean text corpus.

---

## Recommended Reading Order

1. MIT 18.S096 (Matrix Calculus) — 2 weeks
2. MIT 6.079 Lectures 1–5 + Boyd Chapter 1–3 — 3 weeks
3. MIT RES.6-012 (Probability, deeper chapters) — 3 weeks
4. MacKay Information Theory (Chapters 1–6) — 2 weeks
5. MIT 18.065 (selected lectures on SVD, PCA, randomized linear algebra) — 2 weeks
6. MIT 18.650 (Statistics for Applications) — 3 weeks
7. Modern LLM & Systems Bridge + Capstone 1 — 3–4 weeks

This is an ~18-week program at a serious but sustainable pace. Matrix calculus and optimization come first because they unlock derivations everywhere else; Capstone 1 ensures you can turn theory into clean, profiled PyTorch code.

---

## What's Next

After this path, you can specialize based on your goals:

- **Research Engineer / ML Systems:** move to the [Research Engineer Path](research-engineer.md) for GPU/Triton kernels, 5D distributed training, FP8 numerics, and inference/RL serving systems
- **Research:** move to the [Researcher Path](researcher.md) for scaling laws, $\mu$P, RLVR/GRPO, multimodal/interpretability research, and optional rigorous math theory
- **Hands-On Projects:** work systematically through the [Capstones](capstones.md)
