# Calculus

## Overview

Calculus is the mathematics of continuous change. For AI/ML, there are three layers: single-variable calculus (the conceptual foundation), multivariable calculus (extended to functions of many variables), and matrix/vector calculus (the working language of training algorithms). Backpropagation — the algorithm that trains nearly every neural network — is an application of the chain rule from calculus.

---

## The Mathematics

### Single-Variable Calculus

#### Limits and Continuity

The **limit** $\lim_{x \to a} f(x) = L$ means $f(x)$ can be made arbitrarily close to $L$ by taking $x$ sufficiently close to $a$. A function is **continuous** at $a$ if $\lim_{x \to a} f(x) = f(a)$.

Continuity matters for optimization: discontinuous objective functions can have no minimum in a region, or the minimum may not be where the derivative is zero.

#### Derivatives

> 📺 **Visual intuition:** [3Blue1Brown — The paradox of the derivative](https://www.3blue1brown.com/lessons/derivative-paradox)

The **derivative** of $f$ at $x$ is:

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

Geometrically: the slope of the tangent line to $f$ at $x$. Analytically: the instantaneous rate of change.

Key differentiation rules:
- **Power rule:** $\frac{d}{dx} x^n = nx^{n-1}$
- **Product rule:** $\frac{d}{dx}[fg] = f'g + fg'$
- **Chain rule:** $\frac{d}{dx}[f(g(x))] = f'(g(x)) \cdot g'(x)$

The chain rule is the single most important rule for ML — it is the mathematical basis of backpropagation.

Common derivatives in ML:

$$\frac{d}{dx}\sigma(x) = \sigma(x)(1 - \sigma(x)), \quad \frac{d}{dx}\text{ReLU}(x) = \mathbf{1}[x > 0], \quad \frac{d}{dx}\ln x = \frac{1}{x}, \quad \frac{d}{dx}e^x = e^x$$

#### Taylor Series

The **Taylor series** of $f$ around point $a$:

$$f(x) = f(a) + f'(a)(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \frac{f'''(a)}{3!}(x-a)^3 + \cdots$$

The linear truncation $f(x) \approx f(a) + f'(a)(x-a)$ is the **first-order Taylor expansion**. Gradient descent uses this: it steps in the direction that decreases $f$ according to its linear approximation at the current point. Newton's method uses the quadratic (second-order) truncation.

#### Critical Points and Optimization

A **critical point** of $f$ is where $f'(x) = 0$.

The **second derivative test:** if $f'(a) = 0$ and $f''(a) > 0$, then $a$ is a local minimum; if $f''(a) < 0$, a local maximum; if $f''(a) = 0$, inconclusive.

A function is **convex** if $f'' \geq 0$ everywhere. For convex functions, every local minimum is a global minimum — a critical property for optimization.

### Multivariable Calculus

#### Partial Derivatives and the Gradient

> 📺 **Visual intuition:** [3Blue1Brown — Gradient and slope](https://www.3blue1brown.com/lessons/gradient-descent)

For $f: \mathbb{R}^n \to \mathbb{R}$, the **partial derivative** $\frac{\partial f}{\partial x_i}$ is the derivative with respect to $x_i$ holding all other variables fixed.

The **gradient** is the vector of all partial derivatives:

$$\nabla f(x) = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \ldots, \frac{\partial f}{\partial x_n}\right]^\top \in \mathbb{R}^n$$

The gradient points in the direction of steepest ascent of $f$ at $x$. Gradient descent moves in the opposite direction $-\nabla f(x)$.

#### The Jacobian

For $f: \mathbb{R}^n \to \mathbb{R}^m$ (vector-valued), the **Jacobian** is the $m \times n$ matrix of all partial derivatives:

$$J = \frac{\partial f}{\partial x} \in \mathbb{R}^{m \times n}, \qquad J_{ij} = \frac{\partial f_i}{\partial x_j}$$

The Jacobian is the linear map that best approximates $f$ near a point: $f(x + \delta) \approx f(x) + J\delta$.

#### The Hessian

For $f: \mathbb{R}^n \to \mathbb{R}$, the **Hessian** is the $n \times n$ matrix of second partial derivatives:

$$H = \nabla^2 f(x) \in \mathbb{R}^{n \times n}, \qquad H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

The Hessian captures the curvature of $f$. It is always symmetric. At a critical point ($\nabla f = 0$):
- $H$ positive definite (all eigenvalues $> 0$): local minimum
- $H$ negative definite: local maximum
- $H$ indefinite (mixed eigenvalue signs): saddle point

#### The Multivariable Chain Rule

For composite $f(g(x))$ where $g: \mathbb{R}^n \to \mathbb{R}^m$ and $f: \mathbb{R}^m \to \mathbb{R}^k$:

$$\frac{\partial f}{\partial x} = \frac{\partial f}{\partial g} \cdot \frac{\partial g}{\partial x} \quad \longrightarrow \quad J_f \cdot J_g \quad \text{(matrix product of Jacobians)}$$

For a scalar loss $L$ and composite network $h = f_L \circ \cdots \circ f_1$:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial h_L} \cdot \frac{\partial h_L}{\partial h_{L-1}} \cdots \frac{\partial h_1}{\partial x}$$

a product of Jacobians — which is exactly what backpropagation computes.

#### Lagrange Multipliers

To minimize $f(x)$ subject to $g(x) = 0$, form the **Lagrangian** $\mathcal{L}(x, \lambda) = f(x) + \lambda g(x)$ and solve $\nabla \mathcal{L} = 0$. The solution satisfies $\nabla f = -\lambda \nabla g$: the gradients are parallel at the optimum.

**Example in ML:** The max-margin SVM objective is derived via Lagrange multipliers. The dual formulation (which leads to kernel methods) follows from the KKT conditions.

### Matrix Calculus

#### Layout Conventions

Two competing conventions exist for vector-by-vector derivatives:
- **Numerator layout (Jacobian convention):** for $y \in \mathbb{R}^m$ and $x \in \mathbb{R}^n$, the Jacobian $J = \frac{\partial y}{\partial x} \in \mathbb{R}^{m \times n}$ has $J_{ij} = \frac{\partial y_i}{\partial x_j}$. In particular, for a scalar $L$, the Jacobian $\frac{\partial L}{\partial w} \in \mathbb{R}^{1 \times n}$ is a **row vector**.
- **Denominator layout (gradient convention):** $\frac{\partial L}{\partial w} = \nabla_w L \in \mathbb{R}^{n}$ is a **column vector** matching the shape of $w$ (so parameter updates $w \leftarrow w - \eta \nabla_w L$ have matching shapes).

In this guide, we use the **Jacobian (numerator) layout** for vector-valued maps ($J \in \mathbb{R}^{m \times n}$, so the chain rule composes as $J_f J_g$) and write **gradients of scalar losses** $\nabla_w L$ (or $\frac{\partial L}{\partial W}$) with the **same shape as the parameter** ($n \times 1$ for vectors, $m \times n$ for matrices), matching PyTorch/JAX conventions. Always check shapes when reading papers.

#### Key Identities

For scalar loss $L$, weight vector $w \in \mathbb{R}^n$, and data matrix $X \in \mathbb{R}^{m \times n}$ (gradients shaped to match the differentiated variable):

$$\nabla_w (a^\top w) = a$$

$$\nabla_w (w^\top A w) = (A + A^\top)w = 2Aw \quad \text{(if } A \text{ is symmetric)}$$

$$\nabla_w \|Xw - y\|^2 = 2X^\top(Xw - y)$$

$$\nabla_A \text{tr}(AB) = B^\top, \qquad \nabla_A \ln \det A = A^{-\top}$$

#### The Differential Approach

A clean way to compute matrix derivatives: for $dL = \text{tr}(G^\top dW)$, the gradient is $\frac{\partial L}{\partial W} = G$.

**Example:** For $L = \|AW - B\|_F^2$, taking the differential gives $\frac{\partial L}{\partial W} = 2A^\top(AW - B)$.

This approach, taught in MIT 18.S096, avoids index notation and scales to arbitrary tensor shapes.

---

## Relevance to AI and Machine Learning

### Gradient Descent and Variants

All gradient-based training algorithms update parameters by descending the gradient of the loss:

$$\theta \leftarrow \theta - \eta \nabla_\theta L(\theta)$$

**Stochastic Gradient Descent (SGD):** computes the gradient on a random mini-batch rather than the full dataset. Noise from mini-batches can help escape shallow local minima and is computationally far more efficient.

**Momentum:** augments SGD with an exponential moving average of past gradients:

$$v \leftarrow \beta v - \eta \nabla L, \qquad \theta \leftarrow \theta + v$$

**Adam:**

$$m \leftarrow \beta_1 m + (1-\beta_1)\nabla L \qquad \text{(first moment)}$$

$$v \leftarrow \beta_2 v + (1-\beta_2)(\nabla L)^2 \qquad \text{(second moment)}$$

$$\theta \leftarrow \theta - \eta \cdot \hat{m} / (\sqrt{\hat{v}} + \varepsilon) \qquad \text{(bias-corrected update)}$$

Adam maintains per-parameter adaptive learning rates and is the dominant optimizer in deep learning.

### Backpropagation

Backpropagation is the application of the chain rule to the computation graph of the forward pass.

```mermaid
graph LR
    X["x"] --> Z1["z¹ = W¹x + b¹"]
    Z1 --> A1["a¹ = f(z¹)"]
    A1 --> Z2["z² = W²a¹ + b²"]
    Z2 --> A2["a² = f(z²)"]
    A2 --> L["L(ŷ, y)"]

    L -. "∂L/∂a²" .-> A2
    A2 -. "∂L/∂z² = δ²" .-> Z2
    Z2 -. "∂L/∂W² = δ²(a¹)ᵀ" .-> W2["∇W²"]
    Z2 -. "∂L/∂a¹" .-> A1
    A1 -. "∂L/∂z¹ = δ¹" .-> Z1
    Z1 -. "∂L/∂W¹ = δ¹(x)ᵀ" .-> W1["∇W¹"]
```

Define the error signal at layer $l$:

$$\delta^L = \frac{\partial L}{\partial z^L} \qquad \text{(output layer)}$$

$$\delta^l = \left(W^{l+1\top} \delta^{l+1}\right) \odot f'(z^l) \qquad \text{(propagate backward)}$$

The weight gradients are then:

$$\frac{\partial L}{\partial W^l} = \delta^l (a^{l-1})^\top, \qquad \frac{\partial L}{\partial b^l} = \delta^l$$

Without backprop, computing all gradients via finite differences would require $O(n)$ forward passes for $n$ parameters. Backprop computes all $n$ gradients in $O(1)$ forward passes.

### Activation Function Derivatives

**Sigmoid** $\sigma(x) = \frac{1}{1+e^{-x}}$: derivative $\sigma'(x) = \sigma(x)(1-\sigma(x))$. When $\sigma(x) \approx 0$ or $1$, $\sigma'(x) \approx 0$ — causing the **vanishing gradient problem** in deep networks.

**ReLU** $f(x) = \max(0, x)$: derivative is $1$ for $x > 0$, $0$ for $x < 0$. No vanishing gradient for active neurons. This simple insight (Glorot & Bengio, 2011) enabled training of much deeper networks.

**GELU, Swish, SiLU:** smoother variants with nonzero gradients for negative inputs; used in modern transformers.

### Loss Functions and Their Gradients

**Mean Squared Error (regression):**

$$L = \frac{1}{m}\|\hat{y} - y\|^2, \qquad \frac{\partial L}{\partial \hat{y}} = \frac{2}{m}(\hat{y} - y)$$

**Cross-Entropy (classification):**

$$L = -\frac{1}{m}\sum_i \left[y_i \log \hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right]$$

The combination of softmax + cross-entropy has a particularly clean gradient: $\frac{\partial L}{\partial z} = \hat{y} - y$ (predicted minus true), where $z$ are the logits.

### Learning Rate Schedules and Convergence

For an $L$-smooth, $\mu$-strongly convex function with learning rate $\eta = 1/L$:

$$\|\theta_t - \theta^*\|^2 \leq \left(1 - \frac{\mu}{L}\right)^t \|\theta_0 - \theta^*\|^2 \qquad \text{(linear convergence)}$$

The condition number $\kappa = L/\mu$ determines how many steps are needed.

**Cosine annealing:** $\eta(t) = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)$. Smooth decay; widely used in deep learning training.

### Numerical Stability

Mathematically equivalent expressions can behave very differently in finite-precision floating point.

**The log-sum-exp trick:** $\log\sum_j e^{z_j}$ overflows for large $z$. The numerically stable form:

$$\text{LSE}(z) = \max(z) + \log \sum_j e^{z_j - \max(z)}$$

**Stable softmax:** shift by the maximum before exponentiating:

$$\text{softmax}(z)_k = \frac{e^{z_k - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$

Mathematically identical to the naive form but prevents overflow. This is why PyTorch provides `F.log_softmax` and `F.cross_entropy` — the numerically stable implementations combine steps that should not be computed separately.

---

## Resources

### Primary Courses

**MIT 18.01 — Single Variable Calculus**
- https://ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/
- Level: Undergraduate | Prerequisites: High school algebra

**MIT 18.02 — Multivariable Calculus**
- https://ocw.mit.edu/courses/18-02-multivariable-calculus-fall-2007/
- Level: Undergraduate | Prerequisites: 18.01

**MIT 18.S096 — Matrix Calculus for Machine Learning and Beyond (IAP 2023)**
The most ML-relevant calculus course available. Covers the differential approach to matrix derivatives.
- https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/
- GitHub: https://github.com/mitmath/matrixcalc
- Level: Advanced Undergraduate

### Textbook (Free)

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapter 5: Vector Calculus
- PDF: https://mml-book.github.io/book/mml-book.pdf

### Video Series

**3Blue1Brown — Essence of Calculus**
- https://www.3blue1brown.com/topics/calculus

### Key Topics to Master (in order)

1. Derivatives — rules, chain rule, implicit differentiation
2. Taylor series — linear and quadratic approximations
3. Partial derivatives and the gradient
4. Directional derivatives and gradient as steepest ascent
5. Jacobian matrix — vector-valued functions
6. Hessian matrix — second-order curvature information
7. Multivariable chain rule — product of Jacobians
8. Critical points, second-order conditions ($H \succ 0$ = local min)
9. Lagrange multipliers — constrained optimization
10. Matrix/vector derivatives — key identities
11. Backpropagation as chain rule on a computation graph
12. Numerical stability — log-sum-exp, stable softmax
