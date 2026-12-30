# Optimization

## Overview

Optimization is the process of finding the parameters that minimize (or maximize) an objective function. It is the engine of machine learning: training a model is always an optimization problem. The field spans classical mathematical results (convex analysis, duality theory) and practical algorithms (gradient descent, Adam, L-BFGS) that make training billion-parameter models feasible.

---

## The Mathematics

### Fundamentals

A general optimization problem:

$$\begin{aligned}
\text{minimize} \quad & f_0(x) \\
\text{subject to} \quad & f_i(x) \leq 0, \quad i = 1, \ldots, m \\
& h_j(x) = 0, \quad j = 1, \ldots, p
\end{aligned}$$

where $f_0: \mathbb{R}^n \to \mathbb{R}$ is the **objective function**, the $f_i$ are **inequality constraints**, and the $h_j$ are **equality constraints**.

A necessary condition for $x^*$ to be a local minimum (differentiable, unconstrained): $\nabla f_0(x^*) = 0$. A sufficient second-order condition: $\nabla f_0(x^*) = 0$ and $\nabla^2 f_0(x^*) \succ 0$ (Hessian positive definite).

### Convexity

Convexity is the most important structural property in optimization. When present, local minima are global, duality gaps are zero, and efficient algorithms with strong guarantees exist.

#### Convex Sets

A set $C \subseteq \mathbb{R}^n$ is **convex** if for any $x, y \in C$ and $\lambda \in [0,1]$:

$$\lambda x + (1-\lambda)y \in C$$

#### Convex Functions

$f: \mathbb{R}^n \to \mathbb{R}$ is **convex** if $\text{dom}(f)$ is convex and:

$$f(\lambda x + (1-\lambda)y) \leq \lambda f(x) + (1-\lambda)f(y) \quad \forall\, x, y,\; \lambda \in [0,1]$$

Equivalently (for differentiable $f$): $f(y) \geq f(x) + \nabla f(x)^\top(y-x)$ — the function lies above every tangent hyperplane. For twice-differentiable $f$: $f$ is convex iff $\nabla^2 f(x) \succeq 0$ for all $x$.

**Strongly convex** with parameter $\mu > 0$:

$$f(y) \geq f(x) + \nabla f(x)^\top(y-x) + \frac{\mu}{2}\|y-x\|^2$$

Equivalently $\nabla^2 f(x) \succeq \mu I$. Guarantees a unique global minimum and linear convergence of gradient descent.

**$L$-smooth** (Lipschitz gradients): $\|\nabla f(x) - \nabla f(y)\| \leq L\|x-y\|$, equivalently $\nabla^2 f(x) \preceq LI$. Bounds how fast the gradient can change — required for gradient descent to be stable with step size $\eta = 1/L$.

Key examples for ML:
- $f(x) = \|Ax - b\|^2$ is convex (Hessian $= 2A^\top A \succeq 0$)
- Log-loss $-[y \log \sigma(w^\top x) + (1-y)\log(1-\sigma(w^\top x))]$ is convex in $w$
- Neural network losses are **non-convex** (composition with nonlinear activations breaks convexity)

### Duality

#### Lagrangian

The **Lagrangian** combines the objective and constraints:

$$\mathcal{L}(x, \lambda, \nu) = f_0(x) + \sum_i \lambda_i f_i(x) + \sum_j \nu_j h_j(x)$$

where $\lambda_i \geq 0$ are dual variables for inequality constraints and $\nu_j$ for equality constraints.

**Dual function:** $g(\lambda, \nu) = \inf_x \mathcal{L}(x, \lambda, \nu)$. For any $\lambda \geq 0$, $\nu$: $g(\lambda, \nu) \leq p^*$ (the primal optimal value). The dual function is always concave.

**Weak duality:** $d^* \leq p^*$ always. **Strong duality:** $d^* = p^*$ — holds for convex problems satisfying Slater's condition (existence of a strictly feasible point).

#### KKT Conditions

For a convex problem with strong duality, $x^*$ is optimal iff there exist $\lambda^*, \nu^*$ satisfying:

$$\nabla f_0(x^*) + \sum_i \lambda_i^* \nabla f_i(x^*) + \sum_j \nu_j^* \nabla h_j(x^*) = 0 \qquad \text{(stationarity)}$$

$$f_i(x^*) \leq 0, \quad h_j(x^*) = 0 \qquad \text{(primal feasibility)}$$

$$\lambda_i^* \geq 0 \qquad \text{(dual feasibility)}$$

$$\lambda_i^* f_i(x^*) = 0 \quad \forall\, i \qquad \text{(complementary slackness)}$$

**Example — SVM:** the SVM primal is a convex QP. Its dual (via KKT) depends only on inner products $\langle x_i, x_j \rangle$ — replacing these with $k(x_i, x_j)$ gives kernel SVMs.

### First-Order Methods

#### Gradient Descent

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

**Convergence for $L$-smooth convex $f$** with $\eta = 1/L$:

$$f(x_t) - f^* \leq \frac{L\|x_0 - x^*\|^2}{2t} \qquad O(1/t)$$

**Convergence for $\mu$-strongly convex, $L$-smooth $f$:**

$$\|x_t - x^*\|^2 \leq \left(1 - \frac{\mu}{L}\right)^t \|x_0 - x^*\|^2 \qquad \text{(linear / exponential)}$$

The condition number $\kappa = L/\mu$ determines convergence speed.

#### Stochastic Gradient Descent (SGD)

For $f(\theta) = \frac{1}{n}\sum_i f_i(\theta)$, SGD uses a single (or mini-batch) term:

$$x_{t+1} = x_t - \eta_t \nabla f_{i_t}(x_t) \qquad \text{(random index } i_t\text{)}$$

Each step costs $O(\text{batch size})$ instead of $O(n)$. Gradient is unbiased: $\mathbb{E}[\nabla f_i(x)] = \nabla f(x)$. Convergence (convex, diminishing $\eta_t = c/\sqrt{t}$): $O(1/\sqrt{t})$ — slower than GD on convex problems, but each step is $n$ times cheaper.

#### Momentum and Accelerated Methods

**Momentum SGD:**

$$v_{t+1} = \beta v_t + (1-\beta)\nabla f(x_t), \qquad x_{t+1} = x_t - \eta v_{t+1}$$

**Nesterov Accelerated Gradient (NAG):** evaluates gradient at a look-ahead point. Achieves the optimal $O(1/t^2)$ convergence for smooth convex functions — the best possible rate for first-order methods (Nesterov, 1983).

#### Adaptive Methods

**Adam (Adaptive Moment Estimation):**

$$m_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1)\nabla f(x_t) \qquad \text{(first moment)}$$

$$v_t \leftarrow \beta_2 v_{t-1} + (1-\beta_2)(\nabla f(x_t))^2 \qquad \text{(second moment)}$$

$$\hat{m}_t = m_t / (1 - \beta_1^t), \quad \hat{v}_t = v_t / (1 - \beta_2^t) \qquad \text{(bias correction)}$$

$$x_{t+1} = x_t - \eta \cdot \hat{m}_t / (\sqrt{\hat{v}_t} + \varepsilon)$$

Typical hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$, $\eta = 10^{-3}$.

**AdamW:** decouples weight decay from the adaptive update — directly multiplies parameters by $(1 - \eta\lambda)$ rather than adding $\lambda\|x\|^2$ to the loss (which distorts the adaptive second-moment scaling). Standard baseline for transformer training.

#### Modern Matrix-Aware Frontier Optimizers

AdamW treats every weight entry independently (diagonal preconditioning). Recent frontier pretraining increasingly exploits the 2D matrix structure of hidden layers:

**Shampoo & SOAP:** approximate full-matrix preconditioning for a weight matrix $W \in \mathbb{R}^{m \times n}$ via Kronecker-factored left and right preconditioners $L_t = \sum G_s G_s^\top$ and $R_t = \sum G_s^\top G_s$:

$$W_{t+1} = W_t - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4}$$

SOAP runs AdamW inside Shampoo's eigenbasis, capturing cross-coordinate curvature while avoiding Shampoo's hyperparameter sensitivity.

**Muon (MomentUm Orthogonalized by Newton-Schulz):** applies steepest descent under the **spectral norm** on 2D hidden weight matrices by orthogonalizing the momentum matrix $M_t \in \mathbb{R}^{m \times n}$ via 5 fast BF16 Newton-Schulz iterations (approximating the polar factor $UV^\top$ of $M_t = U\Sigma V^\top$ without computing an SVD):

$$X_0 = \frac{M_t}{\|M_t\|_F}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$

$$W_{t+1} = W_t - \eta\, X_5$$

Because every singular value of the update is normalized to $\approx 1$, rare update directions are not drowned out by dominant directions. Muon uses only a single momentum buffer (half the optimizer state memory of AdamW) and consistently improves compute efficiency on LLM pretraining (typically paired with AdamW for 1D parameters, embeddings, and unembedding heads).

### Second-Order Methods

**Newton's method:**

$$x_{t+1} = x_t - [\nabla^2 f(x_t)]^{-1} \nabla f(x_t)$$

Achieves **quadratic convergence** near the optimum: error at step $t+1$ $\propto$ (error at $t$)$^2$. Requires computing and inverting the Hessian: $O(n^2)$ memory, $O(n^3)$ per step — infeasible for neural networks with millions of parameters.

**L-BFGS:** approximates the inverse Hessian using gradient differences across iterations. Stores only the last $m$ gradient vectors: $O(mn)$ memory. The standard choice for convex ML problems with $< \sim 10^5$ parameters.

### Non-Smooth Optimization

**Proximal gradient methods:** for $f(x) + g(x)$ where $f$ is smooth and $g$ is convex but non-smooth:

$$x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t))$$

where the **proximal operator** is $\text{prox}_{\eta g}(v) = \arg\min_x \left[g(x) + \frac{1}{2\eta}\|x-v\|^2\right]$.

For $g(x) = \lambda\|x\|_1$: $\text{prox}(v)_i = \text{sign}(v_i)\max(|v_i| - \eta\lambda, 0)$ — the **soft-thresholding** operator. This implements LASSO efficiently.

---

## Relevance to AI and Machine Learning

### The Neural Network Loss Landscape

Neural network training is a non-convex optimization problem. The loss landscape has:

```mermaid
graph LR
    A[Local minima\nmany, most equally good] 
    B[Saddle points\ngrad = 0, Hessian indefinite]
    C[Flat regions\nlow curvature, good generalization]
    D[Sharp valleys\nlarge Hessian eigenvalues]

    A -->|overparameterization helps| C
    B -->|SGD noise escapes| A
    D -->|large learning rate diverges| B
```

Key observations from research:
- **Overparameterization helps:** when the model has many more parameters than training examples, the loss surface becomes "nicer" (fewer bad local minima)
- **SGD noise:** the noise from mini-batches tends to find flatter minima that generalize better (the "flat minima generalize" hypothesis)
- **Saddle points in high dimensions:** almost all saddle points are unstable — gradient descent rarely gets stuck

### Training Algorithms in Practice

**Gradient clipping:** cap the gradient norm to threshold $\tau$:

$$\text{if } \|\nabla L\| > \tau: \quad \nabla L \leftarrow \nabla L \cdot \tau / \|\nabla L\|$$

Prevents destabilizing large updates in RNNs and very deep transformers.

**Learning rate scheduling:**

| Schedule | Formula / Structure | Use Case |
|---|---|---|
| Cosine annealing | $\eta_{\min} + \frac{1}{2}(\eta_{\max}-\eta_{\min})(1 + \cos\frac{\pi t}{T})$ | Fixed-horizon deep learning |
| Linear warmup + cosine | Ramp $\eta$ from 0 to $\eta_{\max}$ over $n_\text{warm}$ steps, then cosine | Classical LLM pretraining |
| **WSD (Warmup-Stable-Decay)** | Linear warmup → constant $\eta_{\max}$ plateau → rapid decay (10–20% of tokens) | **Frontier LLM pretraining** — allows continual training and on-demand checkpoint annealing without pre-committing to horizon $T$ |
| Step decay | Multiply by $\gamma$ every $k$ epochs | Classical ML |

**Critical Batch Size & Gradient Noise Scale:** mini-batch gradient variance scales as $\sigma^2/B$. McCandlish et al. (2018) define the **gradient noise scale** $B_{\text{noise}} = \frac{\text{tr}(\Sigma)}{\|\nabla L\|^2}$, which predicts the **critical batch size** $B_{\text{crit}}$ where doubling batch size transitions from linear step-count speedup ($B \ll B_{\text{crit}}$) to diminishing returns ($B \gg B_{\text{crit}}$). Knowing $B_{\text{crit}}$ governs how large a cluster can efficiently train a single model run. For width-invariant LR scaling ($\mu$P), see [Scaling & Training Dynamics](scaling-and-training-dynamics.md).

### Sharpness-Aware Minimization (SAM)

Explicitly seeks flat minima by minimizing the worst-case loss in a neighborhood:

$$\min_w \max_{\|\varepsilon\| \leq \rho} L(w + \varepsilon) \approx \min_w L\!\left(w + \rho \frac{\nabla L(w)}{\|\nabla L(w)\|}\right)$$

Requires two gradient computations per step but consistently improves generalization. Flat minima found by SAM are more robust to small perturbations of the weights — a proxy for better generalization.

### Convex Optimization in Classical ML

Many classical ML problems are convex and can be solved to global optimality:

- **Logistic regression:** $\sum_i \log(1 + e^{-y_i w^\top x_i})$ is convex in $w$ → L-BFGS
- **SVMs:** convex QP; dual solved via SMO algorithm
- **LASSO:** convex; solved by coordinate descent with soft-thresholding
- **Ridge regression:** strongly convex; unique closed-form solution $(X^\top X + \lambda I)^{-1}X^\top y$

---

## Resources

### Primary Courses

**MIT 6.079 — Introduction to Convex Optimization**
The best free introduction to convex optimization. Uses Boyd & Vandenberghe as the text.
- https://ocw.mit.edu/courses/6-079-introduction-to-convex-optimization-fall-2009/
- Level: Graduate | Prerequisites: Linear algebra, calculus

**MIT 6.253 — Convex Analysis and Optimization**
- https://ocw.mit.edu/courses/6-253-convex-analysis-and-optimization-spring-2012/
- Level: Graduate

### Textbooks (Free)

**Convex Optimization** — Boyd & Vandenberghe
The definitive reference.
- PDF: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
- Slides: https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapter 7: Continuous Optimization
- PDF: https://mml-book.github.io/book/mml-book.pdf

### Key Topics to Master (in order)

1. Convex sets and convex functions — definitions, examples, operations preserving convexity
2. Optimality conditions — first-order necessary, second-order sufficient
3. Lagrangian duality — dual function, weak and strong duality, Slater's condition
4. KKT conditions — derivation, interpretation, complementary slackness
5. Gradient descent — convergence analysis ($O(1/t)$ convex, linear strongly convex)
6. Stochastic gradient descent — convergence, mini-batching, noise as regularization
7. Momentum and Nesterov acceleration — $O(1/t^2)$ optimal rate
8. Adaptive methods — AdaGrad, RMSprop, Adam, AdamW
9. Second-order methods — Newton, quasi-Newton, L-BFGS
10. Non-smooth optimization — subgradients, proximal gradient, soft-thresholding
11. Neural network loss landscape — saddle points, flat minima, SAM
12. Learning rate schedules — warmup, cosine annealing, WSD (Warmup-Stable-Decay)
13. Frontier pretraining optimization — Muon, Shampoo/SOAP, gradient noise scale, critical batch size
