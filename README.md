# The Ultimate Open-Source Guide to AI & Machine Learning

A rigorous, curated open-source guide to understanding modern Artificial Intelligence and Machine Learning — from core mathematics through deep learning, ML systems, scaling, and current research.

This is not a link dump. Each topic contains a serious summary of the subject, a focused explanation of how and where it applies to AI/ML with concrete examples, and the best freely available resources (open-access textbooks, university courses, technical reports, and papers).

---

## How to Use This Guide

**Start with your goal:**

| Goal | Path |
|---|---|
| No math background, want to do applied ML | [Beginner Path](paths/beginner.md) |
| Working practitioner, want to go deeper | [Practitioner Path](paths/practitioner.md) |
| Focus on ML systems, kernels, distributed training, and serving | [Research Engineer Path](paths/research-engineer.md) |
| Pursuing research, scaling, post-training, or full rigor | [Researcher Path](paths/researcher.md) |
| Hands-on from-scratch implementation projects | [Capstones](paths/capstones.md) |

**Or go directly to a topic:**

| Topic | Core ML Use |
|---|---|
| **Mathematics & Foundations** | |
| [Linear Algebra](topics/linear-algebra.md) | Data representation, neural network layers, SVD, decompositions |
| [Calculus](topics/calculus.md) | Backpropagation, Jacobians, Hessians, matrix calculus |
| [Probability](topics/probability.md) | Probabilistic models, Bayesian inference, EM, latent variables |
| [Statistics](topics/statistics.md) | Model evaluation, estimation, regularization, hypothesis testing |
| [Optimization](topics/optimization.md) | Convexity, duality, AdamW, WSD schedules, Muon, Shampoo/SOAP |
| [Information Theory](topics/information-theory.md) | Loss functions, KL divergence, mutual information, InfoNCE |
| **Applied AI & Machine Learning** | |
| [Traditional Machine Learning](topics/machine-learning.md) | Baselines, tabular data, SVMs, kernels, trees, gradient boosting |
| [Deep Learning](topics/deep-learning.md) | Backprop, CNNs/ResNets, RNNs/LSTMs, modern Transformers |
| [Natural Language Processing](topics/nlp.md) | Language modeling, byte-level BPE, attention, LoRA, ICL, RAG |
| [Computer Vision](topics/computer-vision.md) | Convolutions, detection, segmentation, GANs, diffusion, ViTs |
| [Reinforcement Learning](topics/reinforcement-learning.md) | MDPs, Bellman equations, TD/Q-learning, policy gradients, PPO, RLHF |
| **Systems, Scaling & Modern Research** | |
| [ML Systems & Hardware](topics/ml-systems-and-hardware.md) | GPU/TPU hierarchy, roofline model, Triton kernels, FlashAttention, FP8 |
| [Distributed Training & Inference](topics/distributed-training-and-inference.md) | Collectives, 5D parallelism (FSDP/TP/PP/CP/EP), KV cache, PagedAttention |
| [Scaling & Training Dynamics](topics/scaling-and-training-dynamics.md) | Scaling laws, $\mu$P, training stability, WSD, pretraining data pipelines |
| [Post-Training, RLVR & Agents](topics/post-training-and-rlvr.md) | SFT, DPO, GRPO/RLVR, long-CoT reasoning, async RL, multi-turn agents |
| [Generative & Multimodal Models](topics/generative-and-multimodal.md) | Score SDEs, Flow Matching, DiT/MMDiT, SigLIP, native multimodal models |
| [Evals, Interpretability & Safety](topics/evals-interpretability-and-safety.md) | Pass@k, statistical evals, superposition, SAEs, patching, alignment |
| [Frontier Research](topics/frontier-research.md) | MoE, MLA, hybrid SSMs, quantization, speculative decoding, test-time compute |

**Reference:**

- [Glossary](glossary.md) — Key terms defined concisely

---

## Free Textbooks & Guides

Canonical free references used throughout this guide.

| Resource | Authors | Why It Matters |
|---|---|---|
| [Mathematics for Machine Learning](https://mml-book.github.io/book/mml-book.pdf) | Deisenroth, Faisal, Ong | The most complete single free textbook bridging math and ML |
| [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) | Boyd & Vandenberghe | Definitive reference on optimization; free via Stanford/Cambridge |
| [Introduction to Probability (2nd ed.)](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/d973b10c2587781f86ca4f2aff49098f_MITRES_6_012S18_Textbook.pdf) | Bertsekas & Tsitsiklis | Rigorous probability with full MIT OCW course |
| [Deep Learning](http://www.deeplearningbook.org/) | Goodfellow, Bengio, Courville | Standard deep learning reference; free HTML via MIT Press |
| [Dive Into Deep Learning](https://d2l.ai/) | Zhang et al. | Interactive, code-first deep learning book |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Austin et al. | Systems reference on rooflines, accelerators, sharding, and serving |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Hugging Face | Practical guide to 5D distributed LLM training and GPU profiling |
| [RLHF Book](https://rlhfbook.com/) | Nathan Lambert | Open textbook on SFT, PPO, DPO, GRPO, and post-training |
| [Information Theory: From Coding to Learning](https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf) | Polyanskiy & Wu | Graduate information theory text (MIT 6.441) |

---

## Open Courses

All courses below are free and open access.

| Course | Topic | Level |
|---|---|---|
| [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) | Linear Algebra | Undergraduate |
| [MIT 18.01 / 18.02 Calculus](https://ocw.mit.edu/courses/18-02-multivariable-calculus-fall-2007/) | Single & Multivariable Calculus | Undergraduate |
| [MIT 18.S096 Matrix Calculus for ML](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) | Matrix Calculus | Advanced Undergraduate |
| [MIT RES.6-012 Introduction to Probability](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/) | Probability | Undergraduate |
| [MIT 18.650 Statistics for Applications](https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/) | Statistics | Undergraduate/Graduate |
| [MIT 6.079 / 6.253 Convex Optimization](https://ocw.mit.edu/courses/6-079-introduction-to-convex-optimization-fall-2009/) | Optimization | Graduate |
| [MIT 6.441 Information Theory](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/) | Information Theory | Graduate |
| [MIT 18.657 Mathematics of Machine Learning](https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/) | ML Theory | Graduate |
| [Stanford CS224N / CS231N / Berkeley CS285](https://web.stanford.edu/class/cs224n/) | NLP, Computer Vision, Deep RL | Graduate |
| [Stanford CS336 — Language Modeling from Scratch](https://stanford-cs336.github.io/) | LLMs, Triton, Distributed Systems, Scaling, RL | Graduate |
| [MIT 6.S184 — Flow Matching & Diffusion Models](https://diffusion.csail.mit.edu/) | Score SDEs, Flow Matching, Generative Modeling | Graduate |
| [GPU-Mode Lectures](https://github.com/gpu-mode/lectures) | CUDA, Triton, Profiling, FlashAttention, FP8 | Advanced Systems |
| [ARENA 3.0](https://www.arena.education/curriculum) | Mechanistic Interpretability, Transformers, RL | Advanced |

---

## Principles of This Guide

- **Open source only.** Every resource linked is freely and legally available.
- **Primary sources first.** Original course pages, official open-access textbook PDFs, technical reports, and canonical papers — not summaries of summaries.
- **Math, systems, and implementation.** Understanding why the math works, how it executes on real hardware, and building it from scratch is more durable than memorizing APIs.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to suggest resources, corrections, or new topics.
