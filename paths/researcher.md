# Researcher Path

**Goal:** Build the mathematical depth required to engage with frontier ML research, derive new results, and contribute to theory. This path does not skip steps.

**Assumed background:** Comfortable with all topics in the [Practitioner Path](practitioner.md) — matrix calculus, convex optimization, probability, statistics, information theory.

---

## A Note on Depth

At the research level, mathematics is not a collection of tools to apply — it is a language in which you both read others' results and write your own. The difference between a practitioner and a researcher is not which topics they have seen, but how deeply they can work within them. For this path, "understanding a topic" means being able to prove the main theorems, not just apply the results.

---

## Module 1: Real Analysis and Measure Theory

Real analysis is the foundation beneath calculus and probability. Measure theory is the rigorous foundation of modern probability theory. Without these, proofs involving limits, convergence, and continuous distributions rest on shaky ground.

**Why it matters for ML research:**
- Convergence proofs for optimization algorithms require careful limit arguments
- Rigorous probability (e.g., for PAC-Bayes bounds, generalization theory) requires σ-algebras and measurability
- Functional analysis (Module 2) requires metric spaces and completeness

**Study:**

**Real Analysis:** Work through the first 8 chapters of Rudin's *Principles of Mathematical Analysis* (colloquially "Baby Rudin"). This covers sequences, limits, continuity, differentiation, and integration with full rigor.

**Measure Theory and Probability:** After basic real analysis, study measure-theoretic probability. The standard rigorous treatment for ML researchers is:
- **Probability: Theory and Examples** — Rick Durrett (4th ed., freely available online)
  - https://services.math.duke.edu/~rtd/PTE/PTE5_011119.pdf
  - Chapters 1–3: measure spaces, integration, random variables, expectation
  - Chapter 4: convergence theorems (LLN, CLT with full proofs)

**Key results to understand deeply:**
- Carathéodory extension theorem (how probability measures are constructed)
- Lebesgue dominated convergence theorem (when can limits pass through integrals)
- Radon-Nikodym theorem (defines conditional expectation rigorously; KL divergence requires this)
- Almost sure vs. in-probability vs. in-mean convergence — and their relationships

---

## Module 2: Functional Analysis

Functional analysis extends linear algebra to infinite-dimensional spaces. Directly relevant to kernel methods, Gaussian processes, and the study of neural networks as function approximators.

**Why it matters:**
- Reproducing Kernel Hilbert Spaces (RKHS) — the mathematical setting for kernel methods and SVMs — are Hilbert spaces
- Gaussian Processes are distributions over function spaces
- The Neural Tangent Kernel (NTK) analysis of wide neural networks uses function space reasoning
- Convergence of iterative algorithms is analyzed in Banach spaces

**Study:**
- **Introductory Functional Analysis with Applications** — Erwin Kreyszig
  - Covers Banach spaces, Hilbert spaces, bounded linear operators, spectral theory
  - More accessible than Rudin's functional analysis book for a first pass
- **Kernel Methods in Machine Learning** — Hofmann, Schölkopf, Smola (2008)
  - https://arxiv.org/abs/math/0701907
  - Applies functional analysis directly to ML (kernels, RKHS, SVMs, Gaussian processes)

**Key concepts:**
- Banach and Hilbert spaces (complete normed/inner-product spaces)
- Bounded linear operators and their spectrum
- Reproducing Kernel Hilbert Space (RKHS): the unique RKHS for a kernel k
- The Representer Theorem: optimal solution in RKHS lies in the span of training kernel evaluations

---

## Module 3: Advanced Optimization Theory

**Why it matters:**
- Understanding convergence of SGD for non-convex objectives (neural networks)
- Analyzing variance reduction methods (SVRG, SARAH)
- Optimal transport (used in Wasserstein GANs and domain adaptation)
- Proximal methods, splitting algorithms (ADMM), and their convergence

**Do:** MIT 6.253 — Convex Analysis and Optimization (complete)
- https://ocw.mit.edu/courses/6-253-convex-analysis-and-optimization-spring-2012/

**Reference texts:**
- **Convex Optimization** — Boyd & Vandenberghe (complete, including Chapters 6–11 on algorithms)
  - https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
- **Introductory Lectures on Stochastic Optimization** — John Duchi (Stanford lecture notes)
  - Covers SGD convergence proofs, variance reduction, and adaptive methods with formal analysis
- **Computational Optimal Transport** — Peyré & Cuturi
  - https://arxiv.org/abs/1803.00567
  - Free preprint covering Wasserstein distances, Sinkhorn algorithm, applications in ML

**Key topics:**
- Subgradient methods and convergence for non-smooth objectives
- Variance reduction (SVRG, SARAH): achieve O(1/t) convergence without decreasing step sizes
- Mirror descent: generalization of gradient descent to non-Euclidean geometries
- Frank-Wolfe (conditional gradient) algorithm for constrained optimization
- Proximal point algorithm and its connections to implicit gradient methods
- Optimal transport: Wasserstein distance, dual formulation, regularized OT

---

## Module 4: Statistical Learning Theory

Learning theory provides the mathematical framework for understanding generalization — when and why models that fit training data also work on new data. Essential for research on robustness, distribution shift, and sample efficiency.

**Do:** MIT 18.657 — Mathematics of Machine Learning
- https://ocw.mit.edu/courses/18-657-mathematics-of-machine-learning-fall-2015/

**Reference texts:**
- **Understanding Machine Learning: From Theory to Algorithms** — Shalev-Shwartz & Ben-David
  - https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/understanding-machine-learning-draft.pdf
  - Free draft. Covers PAC learning, VC theory, Rademacher complexity, stability, and more.
- **High-Dimensional Statistics: A Non-Asymptotic Viewpoint** — Wainwright (2019)
  - The modern treatment of concentration inequalities and their applications to learning theory. Graduate level. First few chapters are accessible after real analysis.
- **A PAC-Bayesian Tutorial with A Dropout Bound** — McAllester (2013)
  - Connects PAC-Bayes bounds to Bayesian approaches and deep learning regularization.

**Key topics:**
- PAC learning: sample complexity, agnostic PAC, computational complexity
- VC dimension and its calculation for linear classifiers, neural networks
- Rademacher complexity: a refined measure of function class richness; tighter bounds than VC theory
- Generalization bounds via Rademacher complexity and uniform convergence
- Stability-based generalization bounds: SGD on smooth losses is stable → generalizes
- PAC-Bayes bounds: randomized classifiers, connection to KL divergence
- Double descent and benign overfitting: when classical theory breaks down

---

## Module 5: Advanced Probability and Stochastic Processes

**Why it matters:**
- Stochastic differential equations (SGD analyzed as SDE, diffusion model theory)
- Markov chains and mixing times (MCMC convergence)
- Martingales (online learning, convergence proofs)
- Random matrix theory (spectral distribution of weight matrices, NTK)

**Reference texts:**
- **Stochastic Calculus for Finance II** — Shreve (Chapters 1–4 for SDE background)
  - Best accessible introduction to continuous-time stochastic processes
- **Markov Chains and Mixing Times** — Levin, Peres, Wilmer
  - http://pages.uoregon.edu/dlevin/MARKOV/markovmixing.pdf
  - Free online. Covers mixing times, spectral gaps, and MCMC analysis.
- **Introduction to Random Matrices** — Anderson, Guionnet, Zeitouni (select chapters)
  - Semicircle law, Marchenko-Pastur law. Relevant for understanding the bulk eigenvalue distributions of large weight matrices.

---

## Module 6: Information-Theoretic Foundations

Go beyond the practitioner's information theory to the deeper results.

**Do:** MIT 6.441 — Information Theory (complete)
- https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/

**Reference text:**
- **Elements of Information Theory (2nd ed.)** — Cover & Thomas
  - The definitive graduate text. Work through Chapters 1–12.
- **Polyanskiy & Wu lecture notes** — Modern information theory with finite blocklength
  - Available via the MIT 6.441 course page

**Key topics beyond practitioner level:**
- Rate-distortion theory: optimal compression with bounded distortion
- Channel capacity with feedback and coding theorems
- Method of types and large deviations
- Fisher information and the Cramér-Rao bound (prove them)
- Connections between information theory and statistical mechanics
- Mutual information estimation from samples (neural estimation, MINE)

---

## Module 7: Differential Geometry (for Modern Deep Learning)

Differential geometry studies smooth manifolds — curved spaces that look like Euclidean space locally. Increasingly relevant as the manifold hypothesis (data lies near a low-dimensional manifold in high-dimensional space) is formalized, and as geometric deep learning (graph networks, equivariant networks) grows in importance.

**Why it matters:**
- The parameter space of a neural network is a Riemannian manifold (via the Fisher metric)
- The natural gradient is a Riemannian gradient
- Geometric deep learning: designing networks that respect the symmetries of the data (groups, manifolds)
- Normalizing flows and diffeomorphisms

**Reference texts:**
- **Introduction to Smooth Manifolds** — John Lee (Springer GTM)
  - The standard graduate text. Chapters 1–8 cover the necessary background.
- **Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges** — Bronstein et al.
  - https://arxiv.org/abs/2104.13478
  - Free preprint. The theoretical framework for equivariant neural networks.
- **Information Geometry and Its Applications** — Amari (Springer)
  - The Fisher information metric, exponential families, and natural gradient from the differential geometry perspective.

---

## Recommended Study Order

The modules above have dependencies. A sensible order:

1. **Real Analysis** (prerequisite for everything)
2. **Measure Theory and Probability** (requires real analysis)
3. **Advanced Optimization Theory** (requires calculus, convex analysis from practitioner path)
4. **Functional Analysis** (requires real analysis; enables kernel methods)
5. **Statistical Learning Theory** (requires probability, functional analysis)
6. **Advanced Probability / Stochastic Processes** (requires measure theory)
7. **Advanced Information Theory** (requires probability, real analysis)
8. **Differential Geometry** (requires real analysis; can be done in parallel with 4–7)
9. **[State-of-the-Art & Frontier Research](../topics/frontier-research.md)** (The capstone: understanding the modern physics, memory limits, and algorithmic constraints of production LLMs, including TurboQuant and MoE).

---

## On Reading Papers

At this point, you should be reading papers, not just textbooks. When you read a theoretical ML paper:
- Identify the main theorem. Can you understand the statement precisely?
- Read the proof sketch. Does the argument make sense at a high level?
- Try to reconstruct the key steps before looking at the proof.
- Look up any concepts you don't know. Never skip a definition.

**arXiv categories for ML theory:** cs.LG (machine learning), stat.ML (statistics and ML), math.OC (optimization), math.ST (statistics theory), math.PR (probability).

The mathematical maturity built in this path makes the difference between reading a paper for its conclusions and reading it for its technique — the latter is what makes you able to do research.
