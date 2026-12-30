# Beginner Path

**Goal:** Build the mathematical foundation needed to understand and implement machine learning models — from scratch, no prior math beyond high school algebra assumed.

**Time commitment:** This path is thorough. Expect 6–12 months of consistent study (several hours per week) to complete it with genuine understanding. Shortcuts exist, but depth pays dividends.

---

## Stage 1: Calculus Fundamentals

You need to understand how functions change before you can understand how to optimize them.

**Start here:** 3Blue1Brown — Essence of Calculus
- https://www.3blue1brown.com/topics/calculus
- 11 short videos (~3 hours total). Watch all of them. These build geometric intuition that formal courses often skip.

**Then do:** MIT 18.01 — Single Variable Calculus
- https://ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/
- Focus on: derivatives, the chain rule, Taylor series, basic optimization (finding critical points).
- Do the problem sets. Watching lectures without doing problems does not work.

**You're ready to move on when you can:**
- Compute derivatives of composite functions using the chain rule without looking anything up
- Find and classify critical points of a function (min, max, saddle)
- Write out the first-order Taylor approximation of a function around a point
- Explain intuitively why f'(x) = 0 at a minimum

---

## Stage 2: Linear Algebra

This is the single most important topic for ML. Data, model weights, and transformations are all matrices.

**Start here:** 3Blue1Brown — Essence of Linear Algebra
- https://www.3blue1brown.com/topics/linear-algebra
- 15 videos. Build visual intuition for what matrix multiplication *means* geometrically before treating it algebraically.

**Then do:** MIT 18.06 — Linear Algebra (Gilbert Strang)
- https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- Prioritize: solving Ax = b, the four subspaces, projections, least squares, eigenvalues, SVD.
- Strang's lectures are exceptionally clear. Do the problem sets.

**Reference:** Mathematics for Machine Learning (Deisenroth et al.), Chapters 2–4
- Free PDF: https://mml-book.github.io/book/mml-book.pdf
- More concise than Strang; good for review and connecting concepts to ML.

**You're ready to move on when you can:**
- Multiply matrices and interpret the result as a composed linear transformation
- Solve Ax = b using Gaussian elimination
- Explain the four fundamental subspaces of a matrix
- Compute eigenvalues and eigenvectors for a 2×2 or 3×3 matrix
- State what the SVD is and why it always exists

---

## Stage 3: Multivariable Calculus

Functions in ML have millions of inputs (parameters). You need calculus in multiple dimensions.

**Do:** MIT 18.02 — Multivariable Calculus
- https://ocw.mit.edu/courses/18-02-multivariable-calculus-fall-2007/
- Focus on: partial derivatives, the gradient, gradient as steepest ascent, the chain rule for multivariable functions.
- You can skip the vector calculus sections (Stokes' theorem, etc.) — not needed for most ML.

**Reference:** Mathematics for Machine Learning, Chapter 5 (Vector Calculus)

**You're ready to move on when you can:**
- Compute the gradient ∇f(x) for a multivariable function
- Explain why −∇f(x) is the direction of steepest descent
- Apply the chain rule to compute ∂L/∂w where L depends on w through a composition of functions
- Compute the Jacobian matrix of a vector-valued function

---

## Stage 4: Probability

Every ML model implicitly makes probabilistic assumptions. Understanding why models work requires understanding probability.

**Do:** MIT 18.05 — Introduction to Probability and Statistics
- https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/
- This course covers both probability and statistics. Work through the probability sections first.

**Reference:** Introduction to Probability (Bertsekas & Tsitsiklis)
- Free PDF via MIT OCW: https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/d973b10c2587781f86ca4f2aff49098f_MITRES_6_012S18_Textbook.pdf
- Chapters 1–4 cover the essential material.

**You're ready to move on when you can:**
- Use Bayes' theorem to update beliefs from prior to posterior
- Compute expectations, variance, and covariance
- State and explain the Central Limit Theorem
- Derive the MLE for a Gaussian distribution
- Explain why cross-entropy loss is the negative log-likelihood of a categorical model

---

## Stage 5: Statistics

**Continue:** MIT 18.05 — the statistics sections
- Topics: confidence intervals, hypothesis testing, regression, Bayesian inference.

**Reference:** StatQuest with Josh Starmer — https://statquest.org/video-index/
- Particularly the videos on linear regression, logistic regression, bias/variance tradeoff.

**You're ready to move on when you can:**
- Explain what a p-value is (and what it is not)
- Derive the OLS solution β̂ = (XᵀX)⁻¹Xᵀy
- Explain the bias-variance tradeoff with an example
- Explain why L2 regularization corresponds to a Gaussian prior

---

## Stage 6: Putting It Together — Mathematics for ML

Now consolidate across topics with an ML focus.

**Do:** Mathematics for Machine Learning (Deisenroth, Faisal, Ong) — all chapters
- Free PDF: https://mml-book.github.io/book/mml-book.pdf
- Work through the examples and exercises.

This book was designed to bridge exactly the gap between general mathematics and ML, and reading it after completing the above stages will give it much more meaning.

---

## Stage 7: Introduction to Optimization

**Do:** MIT 6.079 — Introduction to Convex Optimization (first ~5 lectures)
- https://ocw.mit.edu/courses/6-079-introduction-to-convex-optimization-fall-2009/
- Focus on: convex sets and functions, gradient descent, convergence.

**Reference:** Convex Optimization, Boyd & Vandenberghe — Chapters 1–3
- Free PDF: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf

---

## Stage 8: First Applied Models & Build Checkpoints

Do not wait until you finish all pure math to write code. Pair Stages 5–7 with the applied topic pages and small from-scratch implementations:

- **Read:** [Traditional Machine Learning](../topics/machine-learning.md) and [Deep Learning](../topics/deep-learning.md)
- **Watch & Code:** Andrej Karpathy — *Neural Networks: Zero to Hero* (free on YouTube: https://karpathy.ai/zero-to-hero.html)
- **Mandatory coding checkpoints before moving on:**
  1. Implement OLS, Ridge, and Logistic Regression from scratch in NumPy (no scikit-learn) and verify against closed-form / finite-difference gradients.
  2. Build a scalar autograd engine (`micrograd`-style) and train a 2-layer MLP from scratch.
  3. Build and train a tiny character-level decoder-only Transformer in PyTorch (`nanoGPT`-style).

---

## What's Next

After completing this path, you have the mathematical and coding foundation to:
- Read and implement standard ML and deep learning papers
- Move to the [Practitioner Path](practitioner.md) to master matrix calculus, optimization, information theory, and modern LLM/RL foundations
- Eventually specialize via the [Research Engineer Path](research-engineer.md) or [Researcher Path](researcher.md), backed by the [Capstones](capstones.md)
