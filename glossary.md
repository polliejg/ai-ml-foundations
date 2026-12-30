# Glossary

Key terms defined precisely, linked to primary sources. Terms are grouped by topic area. Within each definition, bold terms that appear elsewhere in the glossary are hyperlinked on first use.

---

## Linear Algebra

**Basis**
A set of vectors {v₁, ..., vₙ} in a vector space V is a basis if it is both linearly independent and spans V. Every vector in V can be uniquely written as a linear combination of the basis vectors. The number of basis vectors is the dimension of V.

**Column Space (Image)**
The column space of a matrix A ∈ ℝᵐˣⁿ is the set of all vectors Ax for x ∈ ℝⁿ — the set of all linear combinations of the columns of A. The dimension of the column space is the rank of A.

**Condition Number**
κ(A) = σ_max / σ_min, the ratio of the largest to smallest singular value. Measures how sensitive the solution of Ax = b is to perturbations. High condition number → ill-conditioned problem → slow convergence of iterative solvers and gradient-based optimization.

**Eigenvalue / Eigenvector**
For a square matrix A, a nonzero vector v is an eigenvector with eigenvalue λ if Av = λv. The eigenvalue gives the scale factor by which A stretches or reflects the eigenvector direction.

**Inner Product**
A function ⟨·, ·⟩: V × V → ℝ satisfying symmetry, linearity in the first argument, and positive-definiteness. The standard inner product on ℝⁿ is ⟨u, v⟩ = uᵀv = Σᵢ uᵢvᵢ.

**Linear Independence**
Vectors {v₁, ..., vₖ} are linearly independent if c₁v₁ + ... + cₖvₖ = 0 implies all cᵢ = 0. None of the vectors can be expressed as a linear combination of the others.

**Matrix Rank**
The dimension of the column space of a matrix. Equal to the number of linearly independent columns (equivalently, rows). A matrix A ∈ ℝᵐˣⁿ has rank at most min(m, n).

**Norm**
A function ‖·‖: V → ℝ satisfying non-negativity (‖v‖ ≥ 0), definiteness (‖v‖ = 0 iff v = 0), homogeneity (‖αv‖ = |α|‖v‖), and the triangle inequality (‖u + v‖ ≤ ‖u‖ + ‖v‖). Common norms: ‖v‖₂ (Euclidean), ‖v‖₁ (sum of absolute values), ‖v‖∞ (max absolute value).

**Nullspace (Kernel)**
The nullspace of A is {x : Ax = 0}. It is the set of inputs that A maps to zero — the "lost" directions. Dimension of the nullspace = n − rank(A) (rank-nullity theorem).

**Orthogonal Matrix**
A square matrix Q such that QᵀQ = QQᵀ = I. Equivalently, the columns of Q form an orthonormal basis. Orthogonal matrices preserve lengths and angles; they represent rotations and reflections.

**Positive Definite (PD)**
A symmetric matrix A is positive definite if xᵀAx > 0 for all nonzero x, equivalently if all eigenvalues are positive. Positive semidefinite (PSD): eigenvalues ≥ 0. Covariance matrices are always PSD.

**Singular Value Decomposition (SVD)**
Any matrix A ∈ ℝᵐˣⁿ can be factored as A = UΣVᵀ where U ∈ ℝᵐˣᵐ and V ∈ ℝⁿˣⁿ are orthogonal and Σ ∈ ℝᵐˣⁿ has non-negative diagonal entries (singular values) in decreasing order. The SVD always exists and is the most important decomposition in applied linear algebra.

**Span**
The span of a set of vectors {v₁, ..., vₖ} is the set of all linear combinations c₁v₁ + ... + cₖvₖ. It is the smallest subspace containing all vᵢ.

**Trace**
The trace of a square matrix A is the sum of its diagonal entries: tr(A) = Σᵢ Aᵢᵢ. Key property: tr(AB) = tr(BA) (cyclic property). The trace equals the sum of eigenvalues.

---

## Calculus

**Chain Rule**
If f = g ∘ h (f(x) = g(h(x))), then f'(x) = g'(h(x)) · h'(x). In multiple dimensions: the Jacobian of the composition equals the product of Jacobians. This is the mathematical basis of backpropagation.

**Gradient**
∇f(x) ∈ ℝⁿ: the vector of partial derivatives of f: ℝⁿ → ℝ at x. The gradient points in the direction of steepest ascent. For optimization, we move in the direction −∇f(x) (steepest descent).

**Hessian**
∇²f(x) ∈ ℝⁿˣⁿ: the matrix of second partial derivatives (Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ). Always symmetric. Captures curvature of f. At a critical point, a positive definite Hessian certifies a local minimum.

**Jacobian**
J = ∂f/∂x ∈ ℝᵐˣⁿ: the matrix of all partial derivatives of a vector-valued function f: ℝⁿ → ℝᵐ. Generalizes the derivative to vector-valued functions. The Jacobian is the linear map that best approximates f near a point.

**Lagrange Multiplier**
A scalar λ introduced to convert a constrained optimization problem (minimize f(x) subject to g(x) = 0) into an unconstrained one via the Lagrangian L(x, λ) = f(x) + λg(x). At the optimum: ∇f = −λ∇g.

**Taylor Series**
An approximation of f near a point a: f(x) = f(a) + f'(a)(x−a) + f''(a)/2!(x−a)² + .... The first-order truncation (linear approximation) is the basis of gradient descent; the second-order truncation (quadratic) is the basis of Newton's method.

---

## Probability

**Bayes' Theorem**
p(θ|x) = p(x|θ)p(θ) / p(x). Relates the posterior p(θ|x) to the likelihood p(x|θ) and prior p(θ). The marginal likelihood p(x) = ∫ p(x|θ)p(θ)dθ normalizes the posterior.

**Conditional Independence**
X and Y are conditionally independent given Z (written X ⊥ Y | Z) if p(x,y|z) = p(x|z)p(y|z). The key structural assumption in Bayesian networks and Naive Bayes.

**Expectation**
E[X] = ∫ x p(x) dx (continuous) or Σₓ x P(X=x) (discrete). The mean of the distribution. Linear: E[aX + bY] = aE[X] + bE[Y] always.

**Gaussian (Normal) Distribution**
N(μ, σ²): p(x) = (1/√(2πσ²)) exp(−(x−μ)²/(2σ²)). Characterized entirely by mean μ and variance σ². Arises naturally (Central Limit Theorem). Multivariate: N(μ, Σ) with p(x) ∝ exp(−(x−μ)ᵀΣ⁻¹(x−μ)/2).

**Likelihood**
p(data | θ): the probability of observing the data given parameters θ. As a function of θ (with data fixed), it is the likelihood function. Maximizing it gives the MLE.

**Marginal Distribution**
p(x) = ∫ p(x, y) dy: obtained by integrating (summing) out the variable y from the joint distribution. "Marginalizing out" a variable removes it from the distribution.

**Markov Property**
A stochastic process has the Markov property if the future is conditionally independent of the past given the present: P(Xₜ₊₁ | X₁,...,Xₜ) = P(Xₜ₊₁ | Xₜ). The fundamental property of Markov chains, used in HMMs and MDPs.

**Maximum A Posteriori (MAP) Estimation**
θ_MAP = argmax_θ p(θ|data) = argmax_θ [log p(data|θ) + log p(θ)]. Adds the log-prior to the log-likelihood. For a Gaussian prior: equivalent to L2-regularized MLE.

**Maximum Likelihood Estimation (MLE)**
θ_MLE = argmax_θ Σᵢ log p(xᵢ; θ). Finds parameters that maximize the probability of the observed data. Asymptotically unbiased, consistent, and efficient (achieves the Cramér-Rao bound).

**Prior / Posterior**
The prior p(θ) encodes belief about parameters before seeing data. The posterior p(θ|x) is the updated belief after observing data x, computed via Bayes' theorem.

**Random Variable**
A measurable function X: Ω → ℝ mapping outcomes in a sample space to real numbers. Characterized by its distribution (PMF or PDF). Not a variable in the algebraic sense — its value is determined by the outcome of a random experiment.

**Variance / Covariance**
Var(X) = E[(X−E[X])²] = E[X²] − (E[X])². Cov(X,Y) = E[(X−E[X])(Y−E[Y])]. The covariance matrix of a random vector is Σ = E[(X−μ)(X−μ)ᵀ], always PSD.

---

## Statistics

**Bias-Variance Tradeoff**
E[(ŷ − y)²] = Bias(ŷ)² + Var(ŷ) + σ². For a model: increasing complexity reduces bias but increases variance. The goal is to minimize total error, not just training error.

**Confidence Interval**
An interval [L, U] such that over many repetitions of the experiment, the true parameter falls within [L, U] with stated probability (e.g., 95%). The interval is random; the parameter is fixed. Not the same as a Bayesian credible interval.

**Cross-Validation**
A model evaluation technique that partitions data into k folds; trains k models, each leaving out one fold; tests on the held-out fold. Average test performance estimates generalization error. k=5 or k=10 is standard.

**Fisher Information**
I(θ) = E[(∂/∂θ log p(X;θ))²]: the expected squared score. Measures how much information X carries about θ. Appears in the Cramér-Rao lower bound Var(θ̂) ≥ 1/I(θ). The matrix version defines the natural gradient.

**Ordinary Least Squares (OLS)**
β̂ = (XᵀX)⁻¹Xᵀy: the closed-form solution to minimizing ‖y − Xβ‖². The BLUE (Best Linear Unbiased Estimator) by the Gauss-Markov theorem. Also the MLE under Gaussian noise assumptions.

**p-value**
The probability of observing data at least as extreme as the observed data, assuming the null hypothesis H₀ is true. Small p-value → evidence against H₀. It is NOT the probability that H₀ is true.

**Regularization**
Adding a penalty term to the loss function to prevent overfitting. L2: +λ‖θ‖² (corresponds to Gaussian prior → MAP = ridge regression). L1: +λ‖θ‖₁ (Laplace prior → MAP = LASSO, induces sparsity).

---

## Optimization

**Adam**
Adaptive Moment Estimation. Optimizer maintaining exponential moving averages of gradient (first moment) and squared gradient (second moment), with bias correction. Per-parameter adaptive learning rates. The dominant optimizer for deep learning.

**Convex Function**
f: ℝⁿ → ℝ is convex if f(λx + (1−λ)y) ≤ λf(x) + (1−λ)f(y) for all x, y and λ ∈ [0,1]. For smooth f: equivalent to ∇²f(x) ⪰ 0. Every local minimum of a convex function is a global minimum.

**Gradient Descent**
xₜ₊₁ = xₜ − η∇f(xₜ). Iterative optimization algorithm moving in the direction of steepest descent. Convergence rate for smooth convex f: O(1/t); for strongly convex: linear (exponential).

**KKT Conditions**
Karush-Kuhn-Tucker conditions: necessary (and sufficient for convex problems with strong duality) conditions for optimality in constrained optimization. Include primal/dual feasibility, stationarity, and complementary slackness.

**L-smooth**
A differentiable function f is L-smooth if ‖∇f(x) − ∇f(y)‖ ≤ L‖x−y‖ for all x, y. Equivalently, ∇²f(x) ⪯ LI. The gradient cannot change faster than L. Gradient descent with η ≤ 1/L is guaranteed to decrease the objective.

**Lagrangian**
L(x, λ, ν) = f₀(x) + Σᵢ λᵢfᵢ(x) + Σⱼ νⱼhⱼ(x): combines the objective and constraints into a single function. Used to derive duality theory and the KKT conditions.

**Local Minimum**
A point x* such that f(x*) ≤ f(x) for all x in a neighborhood of x*. For convex functions, every local minimum is global. For non-convex functions (neural networks), many local minima may exist.

**Saddle Point**
A critical point (∇f = 0) that is neither a local min nor local max — the Hessian has both positive and negative eigenvalues. Common in neural network loss landscapes. SGD's noise allows escape from saddle points.

**Stochastic Gradient Descent (SGD)**
Gradient descent using an unbiased estimate of the gradient (single sample or mini-batch) rather than the full gradient. O(batch_size) cost per step. The standard training algorithm for neural networks.

**Strong Convexity**
f is μ-strongly convex if f(y) ≥ f(x) + ∇f(x)ᵀ(y−x) + (μ/2)‖y−x‖² for all x, y. Implies a unique global minimum and linear convergence of gradient descent. Many regularized ML objectives are strongly convex.

---

## Information Theory

**Cross-Entropy**
H(p, q) = −Σₓ p(x) log q(x) = H(p) + KL(p‖q). In ML: loss function equal to the negative log-likelihood of model q under true distribution p. Minimizing cross-entropy over model parameters is equivalent to minimizing KL divergence.

**Entropy**
H(X) = −Σₓ p(x) log p(x): the average surprise (uncertainty) of a random variable. Zero for deterministic variables; log|X| for uniform distributions (maximum entropy). Measured in bits (log₂) or nats (ln).

**Evidence Lower Bound (ELBO)**
ELBO = E_{q(z|x)}[log p(x|z)] − KL(q(z|x) ‖ p(z)). A lower bound on log p(x). Used to train VAEs and in variational inference. Maximizing the ELBO is equivalent to minimizing KL divergence between the approximate and true posterior.

**KL Divergence (Kullback-Leibler Divergence)**
KL(p‖q) = Σₓ p(x) log(p(x)/q(x)) = E_p[log p/q]. Non-negative (= 0 iff p = q). Asymmetric. Measures the information lost when q is used to approximate p. Appears throughout ML in loss functions, VAEs, PPO, and RLHF.

**Mutual Information**
I(X;Y) = H(X) − H(X|Y) = KL(p(x,y) ‖ p(x)p(y)). Symmetric. Zero iff X and Y are independent. Measures how much knowing Y reduces uncertainty about X. Used in feature selection, contrastive learning, and the information bottleneck.

**Perplexity**
PP(p, q) = exp(H(p, q)) = exp(cross-entropy). Standard evaluation metric for language models. A model with perplexity k is as uncertain per token as a uniform distribution over k options. Lower is better.

---

## Deep Learning

**Attention**
Attention(Q, K, V) = softmax(QKᵀ/√dₖ)V. A mechanism that computes a weighted sum of values V, where weights are determined by compatibility between queries Q and keys K (measured by inner product). Core operation in transformers.

**Backpropagation**
Algorithm for computing gradients of the loss with respect to all parameters in a neural network, using the chain rule applied to the computation graph. Forward pass computes activations; backward pass propagates gradients from the loss back through each layer.

**Batch Normalization**
Normalizes a layer's inputs to have zero mean and unit variance over the mini-batch, then applies learnable scale γ and shift β. Reduces internal covariate shift, allows higher learning rates, and provides slight regularization.

**Dropout**
Randomly zeroes activations with probability p during training; to preserve expected activation magnitude, either scale by 1/(1−p) during training (inverted dropout, standard in PyTorch/JAX) or multiply by (1−p) at test time. Acts as a regularizer; approximately equivalent to training an ensemble of 2ⁿ models sharing parameters.

**Gradient Clipping**
Caps the gradient norm to a maximum threshold: if ‖g‖ > t, replace g with g·t/‖g‖. Prevents exploding gradients in RNNs and very deep networks.

**Learning Rate**
The step size η in gradient descent: xₜ₊₁ = xₜ − η∇f(xₜ). The most important hyperparameter in neural network training. Too large: divergence. Too small: slow convergence and risk of getting stuck.

**Overfitting**
When a model performs well on training data but poorly on new data. The model has fit noise in the training data rather than the underlying pattern. Addressed by regularization, more data, or simpler models.

**ReLU (Rectified Linear Unit)**
f(x) = max(0, x). The most widely used activation function in deep learning. Avoids the vanishing gradient problem (gradient = 1 for x > 0), computationally simple, and induces sparsity in activations.

**Softmax**
softmax(z)ₖ = exp(zₖ) / Σⱼ exp(zⱼ). Maps a vector of logits to a probability distribution over classes. Differentiable approximation of the argmax. Combined with cross-entropy loss, gives a clean gradient (ŷ − y).

**Vanishing Gradient**
The phenomenon where gradients become negligibly small as they are propagated through many layers during backpropagation. Caused by activation functions with small derivatives (sigmoid, tanh) when composed many times. Addressed by ReLU activations, residual connections, and batch normalization.

---

## Kernel Methods

**Kernel Function**
k: X × X → ℝ: a symmetric, positive definite function. Implicitly computes inner products in a (possibly infinite-dimensional) feature space: k(x, z) = ⟨φ(x), φ(z)⟩. Enables nonlinear models without explicitly computing φ.

**Kernel Trick**
Many algorithms (SVM, kernel PCA, Gaussian processes) depend on data only through inner products. Replacing inner products with kernel evaluations extends these algorithms to nonlinear feature spaces without explicitly mapping to that space.

**Reproducing Kernel Hilbert Space (RKHS)**
A Hilbert space of functions H_k associated with a kernel k, with the reproducing property: f(x) = ⟨f, k(x, ·)⟩_H for all f ∈ H_k. The mathematical setting for kernel methods. The representer theorem states that optimal solutions in H_k lie in the span of kernel evaluations at training points.

**Support Vector Machine (SVM)**
A classifier that finds the maximum-margin hyperplane separating two classes. The margin is maximized by solving a convex QP. The dual formulation depends only on kernel evaluations — enabling nonlinear classification via the kernel trick.

---

## Frontier Systems, Scaling & Post-Training

**Arithmetic Intensity**
The ratio of floating-point operations (FLOPs) to bytes transferred from memory (FLOPs/byte). Determines whether an operation is compute-bound (intensity > accelerator ridge point, e.g., prefill GEMMs) or memory-bandwidth-bound (intensity < ridge point, e.g., autoregressive decode at small batch size).

**Flow Matching**
A continuous-time generative modeling framework that learns a velocity field v_θ(x_t, t) transporting noise x_0 ~ N(0, I) to data x_1 along simple (often straight-line / rectified) interpolation paths, avoiding the complex noise-schedule tuning and curved trajectories of classical DDPMs.

**FSDP / ZeRO (Fully Sharded Data Parallel)**
Distributed data-parallel training strategies that partition optimizer states (ZeRO-1), gradients (ZeRO-2), and model parameters (ZeRO-3 / FSDP) across workers, gathering parameters on demand via AllGather and reducing gradients via ReduceScatter to eliminate memory redundancy.

**GRPO (Group Relative Policy Optimization)**
A critic-free policy-gradient algorithm used in RLVR (e.g., DeepSeek-R1) that samples a group of G completions per prompt, computes group-normalized advantages A_i = (r_i − mean(r)) / std(r), and applies a clipped PPO-style objective with a KL penalty—removing the memory and instability of a separate value network.

**KV Cache**
In autoregressive transformer decoding, the cached Key and Value projections of all prior tokens so each new token avoids recomputing past K/V tensors. Total memory scales as 2 · L · n_kv · d_h · bytes · S · B, making KV cache bandwidth the dominant bottleneck in long-context inference.

**MFU (Model FLOPs Utilization)**
The ratio of observed throughput (measured in required model FLOPs/sec, e.g., ~6ND per training step for dense transformers) to the accelerator's theoretical peak FLOPs/sec. Standard efficiency metric for large-scale training clusters (typically 35–55% on frontier GPU clusters).

**μP (Maximal Update Parameterization)**
A width-scaling parameterization for initialization, learning rates, and multipliers such that hidden representations and feature updates stay Θ(1) as network width grows. Enables zero-shot hyperparameter transfer from small proxy models to frontier-scale models.

**Muon**
An optimizer for 2D hidden weight matrices that orthogonalizes the momentum update matrix via fast Newton-Schulz iterations (approximating the nearest semi-orthogonal matrix / steepest descent under the spectral norm), often achieving faster convergence than AdamW in LLM pretraining.

**PagedAttention**
An inference-serving memory-management algorithm (introduced in vLLM) that partitions each sequence's KV cache into non-contiguous fixed-size blocks (analogous to OS virtual memory pages), eliminating fragmentation and enabling prefix sharing and high-throughput continuous batching.

**RLVR (Reinforcement Learning with Verifiable Rewards)**
Post-training LLMs with online RL against deterministic, programmatic verifiers (unit tests, math answer checkers, compilers, formal provers) rather than learned human-preference reward models. Drives emergent long-horizon reasoning behaviors such as self-verification and backtracking.

**RMSNorm (Root Mean Square Normalization)**
A simplified layer normalization that normalizes activations solely by their root-mean-square magnitude (omitting mean centering): RMSNorm(x) = g ⊙ x / √(mean(x²) + ε). Standard in modern LLMs due to lower memory traffic and equal or better stability than LayerNorm.

**Roofline Model**
A hardware performance model bounding attainable compute throughput by min(Peak FLOPs/s, Memory Bandwidth × Arithmetic Intensity). Essential for diagnosing whether a kernel or model layer is bottlenecked by compute or memory bandwidth.

**RoPE (Rotary Position Embedding)**
A positional encoding that rotates Query and Key vector pairs by position-dependent angles so that their inner product q_mᵀ k_n depends strictly on relative offset (m − n). Standard in modern LLMs and extensible to long contexts via frequency scaling (e.g., YaRN).

**Sparse Autoencoder (SAE)**
An overcomplete autoencoder with a sparsity penalty (L1, TopK, or JumpReLU) trained on neural network activations to decompose polysemantic neurons into interpretable, monosemantic features—a core tool in mechanistic interpretability.

**SwiGLU**
A gated feed-forward activation block used in modern LLMs: SwiGLU(x) = (SiLU(x W_gate) ⊙ (x W_up)) W_down. Typically uses an intermediate width of (8/3)d to match the parameter count of a standard 4d FFN while consistently lowering validation loss.

**Tensor Parallelism (TP)**
Intra-layer model parallelism (Megatron-LM) that splits individual weight matrices across GPUs (column-parallel followed by row-parallel linear layers), requiring fast high-bandwidth interconnects (e.g., NVLink) for per-layer AllReduce / ReduceScatter communication.

**WSD (Warmup-Stable-Decay)**
A learning rate schedule with linear warmup, an extended constant-LR plateau, and a short rapid decay (annealing) phase. Replaces cosine decay in frontier pretraining because checkpoints along the plateau can be annealed on demand without pre-committing to a total token budget.

---

*For topic-level explanations and ML applications, see the [topic pages](topics/). For learning paths, see [paths/](paths/).*
