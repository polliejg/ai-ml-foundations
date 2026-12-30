# Traditional Machine Learning

## Overview

Traditional (or classical) machine learning encompasses algorithms that learn predictive models from data without relying on deep neural networks. These methods are grounded in statistics and optimization, have well-understood theoretical properties, and remain the state-of-the-art for structured and tabular data. Understanding them is not optional background — they are the direct instantiation of the mathematics in [linear algebra](linear-algebra.md), [calculus](calculus.md), [probability](probability.md), [statistics](statistics.md), and [optimization](optimization.md).

---

## The Mathematics

### Loss Functions

Every supervised learning algorithm minimizes a **loss function** $L(y, \hat{y})$ measuring the discrepancy between true label $y$ and prediction $\hat{y}$.

**Mean Squared Error (regression):**

$$L_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$$

Corresponds to MLE under a Gaussian noise model: $y = f(x) + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2)$.

**Cross-Entropy Loss (classification):**

$$L_{\text{CE}} = -\frac{1}{n}\sum_{i=1}^n \sum_k y_{ik} \log \hat{y}_{ik}$$

Corresponds to MLE under a categorical model. For binary classification: $L = -\frac{1}{n}\sum_i [y_i \log \hat{y}_i + (1-y_i)\log(1-\hat{y}_i)]$.

**Hinge Loss (SVMs):**

$$L_{\text{hinge}} = \frac{1}{n}\sum_{i=1}^n \max(0,\; 1 - y_i(w^\top x_i + b))$$

where $y_i \in \{-1, +1\}$. Zero for correctly classified points with margin $\geq 1$; linear penalty otherwise.

### Regularization

Regularization adds a penalty to the loss, preventing overfitting by shrinking parameters toward zero:

$$L_{\text{reg}}(\theta) = L_{\text{data}}(\theta) + \lambda\, \Omega(\theta)$$

**$L_2$ (Ridge):** $\Omega(\theta) = \|\theta\|^2$. Corresponds to a Gaussian prior $p(\theta) = \mathcal{N}(0, \frac{1}{\lambda}I)$. Shrinks all coefficients uniformly; closed-form solution exists. The ridge regression solution is $(X^\top X + \lambda I)^{-1}X^\top y$ — the $\lambda I$ term makes the matrix invertible even when $X^\top X$ is singular.

**$L_1$ (LASSO):** $\Omega(\theta) = \|\theta\|_1$. Corresponds to a Laplace prior. Induces exact sparsity — many coefficients become exactly zero, performing implicit feature selection. No closed form; solved via coordinate descent with soft-thresholding: $\theta_j \leftarrow \text{sign}(\theta_j)\max(|\theta_j| - \lambda\eta, 0)$.

**Elastic Net:** $\lambda_1\|\theta\|_1 + \lambda_2\|\theta\|^2$. Combines ridge's numerical stability with LASSO's sparsity. Useful when features are correlated (LASSO tends to select one arbitrarily; elastic net can select groups).

### The Kernel Trick

Many algorithms depend on data only through inner products $\langle x_i, x_j \rangle$. The **kernel trick** replaces inner products with a kernel function $k(x_i, x_j) = \langle \phi(x_i), \phi(x_j) \rangle$, implicitly mapping data to a high-dimensional feature space $\phi$ without computing $\phi$ explicitly.

**Mercer's theorem:** $k(x, z)$ is a valid kernel (positive definite) iff it corresponds to an inner product in some Hilbert space. The kernel matrix $K \in \mathbb{R}^{n \times n}$ with $K_{ij} = k(x_i, x_j)$ must be PSD.

Common kernels:
- **Linear:** $k(x, z) = x^\top z$ (no mapping; equivalent to original space)
- **Polynomial:** $k(x, z) = (x^\top z + c)^d$ (maps to all monomials up to degree $d$)
- **RBF (Gaussian):** $k(x, z) = \exp\!\left(-\|x - z\|^2 / 2\sigma^2\right)$ (maps to infinite-dimensional space)

The **Representer Theorem** guarantees that the optimal solution in the RKHS associated with kernel $k$ lies in the span of kernel evaluations at training points: $f^*(x) = \sum_i \alpha_i k(x, x_i)$. This reduces the infinite-dimensional optimization to finding $n$ coefficients $\alpha_i$.

### Information-Theoretic Splitting Criteria

Decision trees split nodes by maximizing the reduction in impurity. For a split partitioning data into left ($L$) and right ($R$) sets:

**Information Gain (ID3, C4.5):**

$$\text{IG} = H(\text{parent}) - \left[\frac{|L|}{n}\,H(L) + \frac{|R|}{n}\,H(R)\right]$$

where $H$ is Shannon entropy. Maximizing information gain is equivalent to maximizing the mutual information $I(X_j; Y)$ between the split feature and the target.

**Gini Impurity (CART):**

$$\text{Gini}(S) = 1 - \sum_k p_k^2$$

where $p_k$ is the fraction of class $k$ in set $S$. Computationally cheaper than entropy; results are nearly identical in practice.

---

## Key Algorithms

### Linear Regression

Model: $\hat{y} = X\beta$ where $X \in \mathbb{R}^{n \times d}$ is the design matrix (with a column of ones for the bias), $\beta \in \mathbb{R}^d$.

**Ordinary Least Squares:** minimizes $\|y - X\beta\|^2$. Closed-form solution (normal equations):

$$\hat{\beta} = (X^\top X)^{-1}X^\top y$$

The BLUE (Best Linear Unbiased Estimator) by the Gauss-Markov theorem. Also the MLE under Gaussian noise.

**Numerically:** solve via QR decomposition ($X = QR \Rightarrow \hat{\beta} = R^{-1}Q^\top y$) or SVD ($X = U\Sigma V^\top \Rightarrow \hat{\beta} = V\Sigma^+ U^\top y$). Never compute $(X^\top X)^{-1}$ directly — it squares the condition number.

### Logistic Regression

Model: $P(y=1 \mid x) = \sigma(w^\top x + b)$ where $\sigma(z) = 1/(1+e^{-z})$. The log-odds (logit) is linear: $\log[P(y=1)/P(y=0)] = w^\top x + b$.

Training: minimize the negative log-likelihood (cross-entropy):

$$L(w, b) = -\sum_{i=1}^n \left[y_i \log \sigma(w^\top x_i + b) + (1-y_i)\log(1 - \sigma(w^\top x_i + b))\right]$$

This is a convex function of $(w, b)$. No closed form, but the gradient is $\nabla_w L = X^\top(\hat{y} - y)$, a clean expression. Solved via L-BFGS or SGD.

**Multiclass (Softmax Regression):** generalize to $K$ classes with weight matrix $W \in \mathbb{R}^{d \times K}$:

$$P(y = k \mid x) = \frac{\exp(w_k^\top x)}{\sum_j \exp(w_j^\top x)}$$

Also convex; gradient $\nabla_W L = X^\top(\hat{Y} - Y)$ where $\hat{Y}, Y$ are $n \times K$ matrices of predicted and true class probabilities.

### Support Vector Machines (SVMs)

```mermaid
graph LR
    subgraph SVM["SVM Geometry"]
        direction TB
        Margin["Maximum Margin Hyperplane\nwᵀx + b = 0"]
        Pos["Positive support vectors\nwᵀx + b = +1"]
        Neg["Negative support vectors\nwᵀx + b = −1"]
        Width["Margin width = 2/‖w‖"]
    end
    Neg --> Margin
    Margin --> Pos
    Width -. "maximize" .-> Margin
```

**Hard-margin SVM (linearly separable data):** find the hyperplane $w^\top x + b = 0$ maximizing the margin $2/\|w\|$:

$$\min_{w,\,b} \frac{1}{2}\|w\|^2 \quad \text{subject to} \quad y_i(w^\top x_i + b) \geq 1 \;\; \forall i$$

A convex quadratic program (QP). The support vectors are the training points on the margin boundary (active constraints).

**Soft-margin SVM (non-separable data):** introduce slack variables $\xi_i \geq 0$:

$$\min_{w,\,b,\,\xi} \frac{1}{2}\|w\|^2 + C\sum_i \xi_i \quad \text{subject to} \quad y_i(w^\top x_i + b) \geq 1 - \xi_i,\;\; \xi_i \geq 0$$

Parameter $C$ controls the tradeoff between margin size and training error.

**Dual formulation (via KKT):**

$$\max_\alpha \sum_i \alpha_i - \frac{1}{2}\sum_i\sum_j \alpha_i\alpha_j y_i y_j x_i^\top x_j \quad \text{s.t.} \quad 0 \leq \alpha_i \leq C,\;\; \sum_i \alpha_i y_i = 0$$

The dual depends only on inner products $x_i^\top x_j$ — replace with $k(x_i, x_j)$ for the kernel SVM. The prediction is $f(x) = \sum_i \alpha_i y_i k(x, x_i) + b$. Solved via the SMO (Sequential Minimal Optimization) algorithm.

### Decision Trees

A decision tree recursively partitions the input space using axis-aligned splits. At each node: choose the feature $j$ and threshold $t$ that maximize information gain (or minimize Gini impurity). Stop when a stopping criterion is met (max depth, min samples, or pure leaf).

**Properties:** Non-parametric, no distributional assumptions, handles mixed feature types, naturally handles interactions. Highly interpretable. But: high variance — small changes in data can produce very different trees.

### Ensemble Methods

**Random Forests:** train $B$ decision trees, each on a bootstrap sample of the data (bagging), and at each split consider only a random subset of $\sqrt{d}$ features (classification) or $d/3$ features (regression). Prediction: majority vote (classification) or average (regression).

The decorrelation via random feature subsets is crucial. If trees were correlated, the ensemble variance would not decrease. For trees with variance $\sigma^2$ and pairwise correlation $\rho$:

$$\text{Var(ensemble)} = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

As $B \to \infty$, the second term vanishes. Only the $\rho\,\sigma^2$ term (irreducible for correlated trees) remains — making low $\rho$ essential.

**Gradient Boosting (XGBoost, LightGBM):** build an additive model $F(x) = \sum_m f_m(x)$ where each $f_m$ is a weak learner fit to the negative gradient of the loss at the current ensemble predictions:

```mermaid
graph LR
    D["Training Data"] --> T1["Tree f₁\n(fit to residuals)"]
    T1 --> R1["Residuals\ngᵢ = −∂L/∂F"]
    R1 --> T2["Tree f₂\n(fit to residuals)"]
    T2 --> R2["Residuals"]
    R2 --> T3["Tree f₃\n..."]
    T3 --> F["F(x) = η·f₁ + η·f₂ + η·f₃ + ..."]
```

$$f_m = \arg\min_f \sum_i L(y_i,\, F_{m-1}(x_i) + f(x_i)) \approx \arg\min_f \sum_i \left[-g_i \cdot f(x_i)\right]$$

where $g_i = \partial L / \partial F\big|_{F = F_{m-1}}$ is the gradient and $-g_i$ is the negative gradient (pseudo-residual, first-order approximation). **XGBoost** uses a second-order Taylor expansion (including the Hessian $h_i = \partial^2 L / \partial F^2$) for more precise tree fitting, and adds $L_1/L_2$ regularization on leaf weights. Gradient boosting is gradient descent in function space.

### K-Means Clustering

Given data $x_1, \ldots, x_n$ and $k$ clusters, find assignments $\{C_1, \ldots, C_k\}$ and centroids $\mu_1, \ldots, \mu_k$ minimizing the within-cluster sum of squares (WCSS):

$$\min_{C,\,\mu} \sum_{j=1}^k \sum_{i \in C_j} \|x_i - \mu_j\|^2$$

```mermaid
graph TD
    Init["Initialize centroids μ₁,...,μₖ\n(k-means++ or random)"]
    Assign["Assignment Step\nCⱼ = {i : j = argminₗ ‖xᵢ − μₗ‖²}"]
    Update["Update Step\nμⱼ = (1/|Cⱼ|) Σᵢ∈Cⱼ xᵢ"]
    Conv{"Converged?"}
    Done["Return centroids\nand assignments"]

    Init --> Assign
    Assign --> Update
    Update --> Conv
    Conv -->|No| Assign
    Conv -->|Yes| Done
```

**Lloyd's algorithm (coordinate descent on WCSS):**
1. **Assignment:** assign each point to the nearest centroid — decreases objective
2. **Update:** set each centroid to the mean of its assigned points — decreases objective

Each step decreases (or maintains) the objective; the algorithm converges to a **local minimum**. **k-means++** initializes centroids with probability proportional to the squared distance from the nearest already-chosen centroid, dramatically improving results.

---

## Resources

### Primary Courses

**Stanford CS229 — Machine Learning** (Andrew Ng)
The definitive free lecture notes on classical ML theory. Covers linear models, SVMs, trees, EM, neural networks with rigorous derivations.
- Free lecture notes: https://cs229.stanford.edu/main_notes.pdf
- Level: Advanced Undergraduate / Graduate | Prerequisites: Linear algebra, probability, calculus

**MIT 15.097 — Prediction: Machine Learning and Statistics**
- https://ocw.mit.edu/courses/15-097-prediction-machine-learning-and-statistics-spring-2012/
- Level: Graduate

### Textbooks (Free)

**The Elements of Statistical Learning (ESL)** — Hastie, Tibshirani, Friedman
The most rigorous freely available reference. Covers all classical methods at graduate depth.
- Free PDF: https://hastie.su.domains/ElemStatLearn/printings/ESLII_print12_toc.pdf

**An Introduction to Statistical Learning (ISL)** — James, Witten, Hastie, Tibshirani
Accessible, R/Python-based companion to ESL. Better starting point for practitioners.
- Free PDF: https://www.statlearning.com/

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapters 9–12 cover linear regression, PCA, Gaussian mixture models, and SVMs with full mathematical derivations.
- PDF: https://mml-book.github.io/book/mml-book.pdf

### Libraries

**Scikit-Learn User Guide** — https://scikit-learn.org/stable/user_guide.html
Not just documentation — the user guide explains every algorithm's mathematical basis alongside its API. An underrated reference.

### Key Topics to Master (in order)

1. Linear regression — normal equations, geometric interpretation (projection), ridge regularization
2. Logistic regression — cross-entropy loss, gradient derivation, softmax generalization
3. Bias-variance tradeoff — formal MSE decomposition
4. LASSO and ridge — when to use each; coordinate descent for LASSO
5. SVMs — primal and dual formulations, KKT conditions, support vectors, hinge loss
6. Kernel functions — Mercer's theorem, RBF kernel, the Representer Theorem
7. Decision trees — splitting criteria (information gain, Gini), overfitting and pruning
8. Bagging and random forests — variance decomposition, why decorrelation reduces error
9. Gradient boosting — gradient descent in function space, XGBoost's second-order method
10. K-means — WCSS objective, Lloyd's algorithm, k-means++ initialization
11. EM algorithm for GMMs (see [Probability](probability.md))
12. Model selection — cross-validation, AIC/BIC, regularization path
