# Statistics

## Overview

Statistics is the science of learning from data under uncertainty. Where probability theory reasons forward from a model to what data we might observe, statistics reasons backward — from observed data to what we can conclude about the model. This inversion is the central challenge of ML: given data, what can we infer about the underlying process that generated it?

---

## The Mathematics

### Estimation Theory

Given data $X_1, \ldots, X_n$ i.i.d. from $p(x;\,\theta)$, an **estimator** $\hat{\theta}(X_1,\ldots,X_n)$ is a function of the data that produces a guess of the true parameter $\theta$.

**Bias:** $\mathbb{E}[\hat{\theta}] - \theta$. An estimator is **unbiased** if its expectation equals the true parameter.

**Variance:** $\text{Var}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2]$.

**Mean Squared Error:**

$$\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2] = \text{Bias}(\hat{\theta})^2 + \text{Var}(\hat{\theta})$$

This decomposition is the **bias-variance tradeoff** in its most fundamental form.

### Fisher Information and the Cramér-Rao Bound

The **Fisher information:**

$$I(\theta) = \mathbb{E}\!\left[\left(\frac{\partial}{\partial\theta}\log p(X;\,\theta)\right)^2\right] = -\mathbb{E}\!\left[\frac{\partial^2}{\partial\theta^2}\log p(X;\,\theta)\right]$$

**Cramér-Rao lower bound:**

$$\text{Var}(\hat{\theta}) \geq \frac{1}{I(\theta)}$$

No unbiased estimator can have variance below this bound. The MLE is **asymptotically efficient**: it achieves the Cramér-Rao bound as $n \to \infty$.

### The Bias-Variance Tradeoff in ML

For model $\hat{f}$ trained to predict $Y$ from $X$, the expected prediction error decomposes as:

$$\mathbb{E}[(Y - \hat{f}(x^*))^2] = \underbrace{\sigma^2}_{\text{irreducible noise}} + \underbrace{\text{Bias}(\hat{f}(x^*))^2}_{\text{systematic error}} + \underbrace{\text{Var}(\hat{f}(x^*))}_{\text{estimation variability}}$$

- **High bias (underfitting):** model too simple — train error ≈ test error, both high
- **High variance (overfitting):** model too sensitive to training data — train error low, test error >> train error

```mermaid
graph LR
    Complexity["Model Complexity →"]
    subgraph Error
        Bias["Bias²\n(decreases)"]
        Variance["Variance\n(increases)"]
        Total["Total Error\n(U-shaped)"]
    end
    Complexity --> Bias
    Complexity --> Variance
    Bias --> Total
    Variance --> Total
```

The **double descent phenomenon** (modern finding): increasing model size *beyond* interpolation (zero training error) can *decrease* test error. Overparameterized models trained with gradient descent exhibit implicit regularization, finding minimum-norm solutions that generalize.

### Frequentist Inference

#### Confidence Intervals

A **95% confidence interval** $[L, U]$ for $\theta$ has the property that over many repeated experiments, 95% of such intervals contain the true $\theta$. Note: it is **not** correct to say "there is a 95% probability that $\theta \in [L,U]$" — $\theta$ is fixed; the interval is random.

For the Gaussian mean with known variance:

$$\theta \in \left[\bar{x} \pm 1.96\,\frac{\sigma}{\sqrt{n}}\right] \quad \text{at 95\% confidence}$$

Width scales as $\sigma/\sqrt{n}$ — to halve uncertainty, quadruple the data.

#### Hypothesis Testing

**Null hypothesis $H_0$** vs. **alternative $H_1$.**

**p-value:** probability of observing data at least as extreme as observed, assuming $H_0$ is true. Small $p$-value → evidence against $H_0$.

| | $H_0$ True | $H_0$ False |
|---|---|---|
| Reject $H_0$ | Type I Error ($\alpha$) | Correct (Power) |
| Fail to reject $H_0$ | Correct | Type II Error ($\beta$) |

**Multiple testing:** when testing $m$ hypotheses simultaneously, false positives accumulate. **Bonferroni correction:** use $\alpha/m$ as the threshold — controls family-wise error rate. **Benjamini-Hochberg:** controls the false discovery rate (FDR) — more powerful in high-dimensional settings.

### Regression

#### Ordinary Least Squares (OLS)

Model: $y = X\beta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$.

Minimize $\|y - X\beta\|^2$. Closed-form solution:

$$\hat{\beta}_{\text{OLS}} = (X^\top X)^{-1}X^\top y$$

The **Gauss-Markov theorem:** $\hat{\beta}_{\text{OLS}}$ is the **BLUE** (Best Linear Unbiased Estimator) — minimum variance among all unbiased linear estimators. Also the MLE under Gaussian noise.

**Numerically:** solve via QR ($X = QR \Rightarrow \hat{\beta} = R^{-1}Q^\top y$) or SVD. Never compute $(X^\top X)^{-1}$ directly — it squares the condition number.

#### Regularized Regression

**Ridge ($L_2$):**

$$\hat{\beta}_{\text{Ridge}} = \arg\min_\beta \|y - X\beta\|^2 + \lambda\|\beta\|^2 = (X^\top X + \lambda I)^{-1}X^\top y$$

The $\lambda I$ term makes the matrix invertible even when $X^\top X$ is singular. Shrinks all coefficients toward zero uniformly. Under Gaussian noise $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$, Ridge is MAP estimation with Gaussian prior $p(\beta) = \mathcal{N}(0, \frac{\sigma^2}{\lambda}I)$.

**LASSO ($L_1$):**

$$\hat{\beta}_{\text{LASSO}} = \arg\min_\beta \|y - X\beta\|^2 + \lambda\|\beta\|_1$$

Induces exact sparsity — many coefficients become exactly zero. No closed form; solved via coordinate descent with soft-thresholding: $\hat{\beta}_j \leftarrow \text{sign}(\hat{\beta}_j)\max(|\hat{\beta}_j| - \lambda\eta, 0)$. MAP with Laplace prior.

### Bayesian Statistics

In Bayesian statistics, parameters are random variables with a prior $p(\theta)$. Inference produces the posterior $p(\theta \mid \text{data})$.

**Conjugate priors** — the posterior has the same functional form as the prior:

| Likelihood | Conjugate Prior | Posterior Update |
|---|---|---|
| Bernoulli($p$) | Beta($\alpha, \beta$) | Beta($\alpha + \text{successes}, \beta + \text{failures}$) |
| Categorical($\pi$) | Dirichlet($\alpha$) | Dirichlet($\alpha + \text{counts}$) |
| $\mathcal{N}(\mu, \sigma^2)$ ($\sigma$ known) | $\mathcal{N}(\mu_0, \sigma_0^2)$ | $\mathcal{N}$(updated) |

**Markov Chain Monte Carlo (MCMC):** when the posterior is intractable, MCMC constructs a Markov chain whose stationary distribution is the posterior. Drawing samples from the chain approximates the posterior.

**Variational Inference (VI):** approximate the posterior $p(\theta \mid \text{data})$ by optimizing over a tractable family $q(\theta;\,\phi)$:

$$\phi^* = \arg\min_\phi \text{KL}(q(\theta;\,\phi) \| p(\theta \mid \text{data}))$$

Converts inference to optimization. Used in VAEs (see [Information Theory](information-theory.md)) and scalable Bayesian methods.

### Model Selection

**Cross-validation:** partition data into $k$ folds; train on $k-1$, test on the remaining fold; average across $k$ splits. Estimates generalization error without assuming a model form.

**AIC:** $2k - 2\ln\hat{L}$ — penalizes parameters; selects the model minimizing AIC.

**BIC:** $k\ln(n) - 2\ln\hat{L}$ — more severe penalty; consistent model selection.

Both are derived from approximations to the log marginal likelihood $\log p(\text{data} \mid \text{model})$.

---

## Relevance to AI and Machine Learning

### Learning Theory

**PAC learning:** a hypothesis class $\mathcal{H}$ is PAC-learnable if, with probability $\geq 1-\delta$, a learner outputs $h \in \mathcal{H}$ with error $\leq \varepsilon$ using:

$$m = O\!\left(\frac{1}{\varepsilon}\log\frac{|\mathcal{H}|}{\delta}\right) \quad \text{examples}$$

**VC dimension:** the maximum number of points that can be shattered (correctly classified in all possible labelings) by $\mathcal{H}$. For linear classifiers in $\mathbb{R}^n$: VC dim $= n+1$.

**Generalization bound (VC theory):** with probability $\geq 1 - \delta$:

$$R(h) \leq \hat{R}(h) + O\!\left(\sqrt{\frac{d_{\text{VC}}\log n - \log\delta}{n}}\right)$$

where $R(h)$ is true risk, $\hat{R}(h)$ is empirical risk, and $d_{\text{VC}}$ is VC dimension.

**Rademacher complexity:** a sharper measure of hypothesis class richness, giving tighter bounds especially for real-valued function classes. Defined as:

$$\mathfrak{R}_n(\mathcal{H}) = \mathbb{E}_{\sigma, S}\!\left[\sup_{h \in \mathcal{H}} \frac{1}{n}\sum_{i=1}^n \sigma_i h(x_i)\right]$$

where $\sigma_i \in \{-1, +1\}$ are Rademacher random variables.

### Model Evaluation

**Classification metrics** (for binary classification with threshold applied):

$$\text{Accuracy} = \frac{TP + TN}{n}, \quad \text{Precision} = \frac{TP}{TP+FP}, \quad \text{Recall} = \frac{TP}{TP+FN}$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

**AUC-ROC:** area under the ROC curve (TPR vs. FPR as threshold varies). Threshold-independent; AUC $= 0.5$ for random classifier, $1.0$ for perfect.

**Regression metrics:** MSE, MAE, $R^2 = 1 - \text{RSS}/\text{TSS}$. $R^2 = 1$ means perfect fit; $R^2 \leq 0$ means worse than predicting the mean.

**Calibration:** a model is well-calibrated if when it says "70% probability," the event occurs 70% of the time. **Expected Calibration Error (ECE)** bins predictions and measures the average gap between predicted probability and observed frequency. **Temperature scaling** (dividing logits by $T > 1$) is the simplest calibration method.

### Statistical Testing for ML

**Comparing models:** use a paired $t$-test or Wilcoxon signed-rank test on per-sample metrics across multiple random seeds or CV folds. Single-run comparisons are unreliable.

**Bootstrapping:** resample the dataset with replacement $B$ times; compute the statistic on each resample; use the spread of results to estimate confidence intervals. Assumption-free.

**Permutation tests:** to test if model A is better than B, shuffle the assignment of predictions to models and compare the observed difference to the distribution under the null (random assignment). Exact and model-free.

### Feature Importance

**Mutual information:** $I(X_j; Y)$ measures how much knowing feature $j$ reduces uncertainty about the target. High MI → feature is informative.

**LASSO:** performs automatic feature selection — irrelevant features get exactly zero weight.

**Permutation importance:** measure the drop in performance when feature $j$ is randomly shuffled. Large drop → feature is important.

**SHAP (SHapley Additive exPlanations):** game-theoretic attribution of predictions to features. Consistent and locally accurate for any model.

---

## Resources

### Primary Courses

**MIT 18.05 — Introduction to Probability and Statistics**
- https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/
- Level: Undergraduate

**MIT 18.650 — Statistics for Applications**
- https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/
- Level: Undergraduate/Graduate

### Textbooks (Free)

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapter 8: When Models Meet Data (MLE, Bayesian inference, EM)
- PDF: https://mml-book.github.io/book/mml-book.pdf

**Introduction to Probability** — Bertsekas & Tsitsiklis (later chapters cover statistics)
- PDF: https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/d973b10c2587781f86ca4f2aff49098f_MITRES_6_012S18_Textbook.pdf

### Video Series

**StatQuest with Josh Starmer** — https://statquest.org/video-index/
Particularly strong on linear models, regularization, Bayesian statistics, and model evaluation.

### Key Topics to Master (in order)

1. Point estimation — bias, variance, MSE decomposition
2. Fisher information and the Cramér-Rao lower bound
3. MLE — asymptotic properties (consistency, efficiency, normality)
4. Confidence intervals — construction and correct interpretation
5. Hypothesis testing — $p$-values, Type I/II error, power
6. OLS — normal equations, Gauss-Markov theorem
7. Ridge and LASSO — when to use each; coordinate descent for LASSO
8. The bias-variance tradeoff — formal decomposition and practical implications
9. Cross-validation and model selection — AIC, BIC
10. Bayesian inference — conjugate priors, posterior computation
11. MCMC and variational inference
12. Learning theory — VC dimension, PAC bounds, Rademacher complexity
13. Model evaluation — calibration, AUC-ROC, statistical significance testing
