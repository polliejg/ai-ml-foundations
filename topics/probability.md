# Probability Theory

## Overview

Probability theory provides the formal framework for reasoning under uncertainty. In ML, uncertainty is everywhere: data is noisy, models are approximations, predictions are inherently uncertain. Probability theory provides the language to quantify and reason about this uncertainty rigorously — from the basic rules of probability through distributions, conditioning, expectation, and Bayesian inference.

---

## The Mathematics

### Probability Spaces

A **probability space** is a triple $(\Omega, \mathcal{F}, P)$:
- $\Omega$ (sample space): the set of all possible outcomes
- $\mathcal{F}$ (σ-algebra): a collection of subsets of $\Omega$ closed under complement and countable union
- $P$ (probability measure): $P: \mathcal{F} \to [0,1]$ satisfying $P(\Omega) = 1$ and countable additivity

A **random variable** $X: \Omega \to \mathbb{R}$ is a measurable function mapping outcomes to real numbers.

**Discrete random variables** are characterized by a **PMF**: $P(X = x)$.

**Continuous random variables** are characterized by a **PDF** $p(x)$ such that $P(a \leq X \leq b) = \int_a^b p(x)\,dx$, with $p(x) \geq 0$ and $\int p(x)\,dx = 1$.

### Key Distributions

#### Discrete

**Bernoulli($p$):** $P(X=1) = p$, $P(X=0) = 1-p$. Mean: $p$. Variance: $p(1-p)$.

**Binomial($n$, $p$):** $P(X=k) = \binom{n}{k}p^k(1-p)^{n-k}$. Models $n$ independent Bernoulli trials.

**Categorical($p_1,\ldots,p_k$):** $P(X=i) = p_i$, $\sum p_i = 1$. The distribution that softmax outputs parameterize.

**Poisson($\lambda$):** $P(X=k) = e^{-\lambda}\lambda^k / k!$. Models event counts. Mean $=$ Variance $= \lambda$.

#### Continuous

**Gaussian (Normal) $\mathcal{N}(\mu, \sigma^2)$:**

$$p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Mean: $\mu$. Variance: $\sigma^2$. Arises naturally via the Central Limit Theorem. Its log is a quadratic — the foundation of least squares.

**Multivariate Gaussian $\mathcal{N}(\mu, \Sigma)$:**

$$p(x) = \frac{1}{\sqrt{(2\pi)^n \det\Sigma}} \exp\!\left(-\frac{1}{2}(x-\mu)^\top \Sigma^{-1}(x-\mu)\right)$$

where $\mu \in \mathbb{R}^n$ and $\Sigma \in \mathbb{R}^{n \times n}$ is symmetric PSD. The exponent is the **Mahalanobis distance** — a measure of distance scaled by the covariance structure.

**Beta($\alpha, \beta$):** supported on $[0,1]$. Natural prior over probabilities. Conjugate to the Bernoulli/Binomial.

**Dirichlet($\alpha$):** distribution over the probability simplex. Conjugate prior to the Categorical. Used in topic models (LDA).

### Joint, Marginal, and Conditional Distributions

For two random variables $X$ and $Y$:

**Marginalization:**

$$p(x) = \int p(x, y)\,dy$$

**Conditional distribution:**

$$p(y \mid x) = \frac{p(x, y)}{p(x)}$$

**Chain rule of probability:**

$$p(x_1, x_2, \ldots, x_n) = p(x_1) \prod_{i=2}^{n} p(x_i \mid x_1, \ldots, x_{i-1})$$

**Independence:** $X \perp Y$ iff $p(x, y) = p(x)p(y)$.

**Conditional independence:** $X \perp Y \mid Z$ iff $p(x, y \mid z) = p(x \mid z)p(y \mid z)$. The key structural assumption in Bayesian networks and Naive Bayes.

### Bayes' Theorem

$$\underbrace{p(\theta \mid x)}_{\text{posterior}} = \frac{\underbrace{p(x \mid \theta)}_{\text{likelihood}} \; \underbrace{p(\theta)}_{\text{prior}}}{\underbrace{p(x)}_{\text{evidence}}}$$

The **evidence** $p(x) = \int p(x \mid \theta)\,p(\theta)\,d\theta$ is the normalizing constant — often intractable, which motivates approximate inference.

```mermaid
graph LR
    Prior["Prior p(θ)\nour belief before data"]
    Likelihood["Likelihood p(x|θ)\nwhat data each θ predicts"]
    Posterior["Posterior p(θ|x)\nupdated belief after data"]
    Prior -->|"× likelihood"| Posterior
    Likelihood -->|"× prior"| Posterior
    Posterior -->|"becomes next prior"| Prior
```

The posterior concentrates around the true parameter value as data accumulates (Bernstein-von Mises theorem).

### Expectation and Variance

$$\mathbb{E}[X] = \int x\, p(x)\,dx \qquad \text{(continuous)}$$

Key properties:
- **Linearity:** $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ (always, regardless of dependence)
- **LOTUS:** $\mathbb{E}[g(X)] = \int g(x)\,p(x)\,dx$
- **Tower property:** $\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]$

$$\text{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

$$\text{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])] = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$$

The **covariance matrix** of a random vector $X \in \mathbb{R}^n$:

$$\Sigma = \text{Cov}(X) = \mathbb{E}[(X-\mu)(X-\mu)^\top] \in \mathbb{R}^{n \times n}$$

Always symmetric PSD.

### Limit Theorems

**Law of Large Numbers (LLN):** for i.i.d. $X_1, X_2, \ldots$ with $\mathbb{E}[X] = \mu$:

$$\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{p} \mu \quad \text{as } n \to \infty$$

This is why empirical averages (e.g., training loss over a mini-batch) are reliable estimates of expectations.

**Central Limit Theorem (CLT):** for i.i.d. $X_1, \ldots, X_n$ with mean $\mu$ and variance $\sigma^2$:

$$\sqrt{n}\,\frac{\bar{X}_n - \mu}{\sigma} \xrightarrow{d} \mathcal{N}(0, 1) \quad \text{as } n \to \infty$$

Equivalently, $\bar{X}_n \approx \mathcal{N}(\mu, \sigma^2/n)$ for large $n$, regardless of the distribution of $X_i$. This is why Gaussian noise models are so ubiquitous — sums of many independent effects are Gaussian. It also tells us: mini-batch gradient estimates have variance $\sigma^2/m$, so larger batches give more reliable estimates.

### Concentration Inequalities

**Chebyshev:** $P(|X - \mu| \geq k\sigma) \leq 1/k^2$. Applies to any distribution.

**Hoeffding:** for sum $S_n = X_1 + \cdots + X_n$ of independent bounded variables $X_i \in [a_i, b_i]$:

$$P(|S_n - \mathbb{E}[S_n]| \geq t) \leq 2\exp\!\left(\frac{-2t^2}{\sum_i (b_i - a_i)^2}\right)$$

Probability decays exponentially in $t^2$. Much tighter than Chebyshev for bounded variables. Underpins PAC learning sample complexity bounds.

### Common Probability Models

**Gaussian Mixture Models (GMMs):**

$$p(x) = \sum_{k=1}^K \pi_k\, \mathcal{N}(x;\, \mu_k, \Sigma_k), \qquad \sum_k \pi_k = 1$$

Fit via the **EM algorithm.** The latent variable $z \in \{1,\ldots,K\}$ indicates which component generated each point.

**The Expectation-Maximization (EM) Algorithm:**

- **E-step:** compute the posterior over latent variables given current parameters $\theta^t$:

$$Q(\theta \mid \theta^t) = \mathbb{E}_{z \mid x, \theta^t}[\log p(x, z;\, \theta)]$$

For a GMM, this means computing responsibilities $r_{ki} = P(z_i = k \mid x_i, \theta^t) = \frac{\pi_k \mathcal{N}(x_i;\mu_k,\Sigma_k)}{\sum_j \pi_j \mathcal{N}(x_i;\mu_j,\Sigma_j)}$.

- **M-step:** update parameters by maximizing $Q$:

$$\theta^{t+1} = \arg\max_\theta Q(\theta \mid \theta^t)$$

For a GMM this gives closed-form updates: new means are responsibility-weighted sample means; new covariances are responsibility-weighted sample covariances.

EM monotonically increases $\log p(x;\,\theta)$ at each step (by Jensen's inequality) and converges to a local maximum.

---

## Relevance to AI and Machine Learning

### Maximum Likelihood Estimation (MLE)

Given data $x_1, \ldots, x_m$ i.i.d. from $p(x;\,\theta)$, MLE finds:

$$\theta_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^m \log p(x_i;\, \theta)$$

**Example — Gaussian MLE:** for $x_i \sim \mathcal{N}(\mu, \sigma^2)$:

$$\log p(x;\, \mu, \sigma^2) = \sum_i\!\left[-\frac{\log(2\pi\sigma^2)}{2} - \frac{(x_i - \mu)^2}{2\sigma^2}\right]$$

Maximizing gives $\hat{\mu} = \bar{x}$ (sample mean) and $\hat{\sigma}^2 = \frac{1}{m}\sum(x_i - \bar{x})^2$ (sample variance). Minimizing the negative log-likelihood of a Gaussian is exactly minimizing MSE — this is why MSE loss corresponds to assuming Gaussian noise.

**Cross-entropy loss:** the negative log-likelihood of a categorical model is:

$$L = -\sum_i \sum_k \mathbf{1}[y_i = k]\log \hat{y}_{ik}$$

Training a classifier with cross-entropy is doing MLE under a categorical likelihood model.

### Probabilistic Interpretation of Regularization

**L2 (weight decay):** minimizing $\text{NLL}(\theta) + \lambda\|\theta\|^2$ is equivalent to MAP estimation with a Gaussian prior $p(\theta) = \mathcal{N}(0, \frac{1}{2\lambda}I)$ (for Gaussian-noise regression $\|y - X\beta\|^2 + \lambda\|\beta\|^2$ with noise variance $\sigma^2$, the corresponding prior is $\mathcal{N}(0, \frac{\sigma^2}{\lambda}I)$).

**L1 (LASSO):** equivalent to MAP with a Laplace prior $p(\theta) \propto e^{-\lambda\|\theta\|_1}$. The sharp peak of the Laplace at 0 induces sparsity.

### Variational Autoencoders (VAEs)

VAEs define a latent variable model $p(x, z) = p(z)\,p(x \mid z)$ with prior $p(z) = \mathcal{N}(0, I)$. The encoder approximates the posterior $q_\phi(z \mid x) \approx p(z \mid x)$. Training maximizes the **ELBO**:

$$\text{ELBO} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x \mid z)] - \text{KL}(q_\phi(z \mid x) \;\|\; p(z))$$

For Gaussian $q_\phi = \mathcal{N}(\mu, \text{diag}(\sigma^2))$:

$$\text{KL}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(0, I)) = \frac{1}{2}\sum_j\left(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\right)$$

This closed form makes the ELBO differentiable and trainable via backpropagation. The KL term regularizes the encoder, preventing it from memorizing individual inputs.

### Diffusion Models

Define a forward process that progressively adds Gaussian noise over $T$ steps:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\, \sqrt{1-\beta_t}\, x_{t-1},\, \beta_t I\right)$$

Using the reparameterization $\bar{\alpha}_t = \prod_{s \leq t}(1-\beta_s)$, one can sample $x_t$ directly from $x_0$ in closed form:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$

A neural network $\varepsilon_\theta(x_t, t)$ is trained to predict the noise $\varepsilon$. These models (Stable Diffusion, DALL-E 3) are among the most powerful generative models known.

---

## Resources

### Primary Courses

**MIT RES.6-012 — Introduction to Probability** (Tsitsiklis, Bertsekas)
The most rigorous and complete free probability course available.
- https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/
- Level: Undergraduate | Prerequisites: Calculus

**MIT 18.05 — Introduction to Probability and Statistics**
Covers both topics with a Bayesian emphasis.
- https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/

### Textbooks (Free)

**Introduction to Probability (2nd ed.)** — Bertsekas & Tsitsiklis
- PDF: https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/d973b10c2587781f86ca4f2aff49098f_MITRES_6_012S18_Textbook.pdf

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapter 6: Probability and Distributions
- PDF: https://mml-book.github.io/book/mml-book.pdf

### Video Series

**StatQuest with Josh Starmer** — https://statquest.org/video-index/

### Key Topics to Master (in order)

1. Sample spaces, events, probability axioms
2. Conditional probability, independence, Bayes' theorem
3. Discrete distributions (Bernoulli, Binomial, Categorical, Poisson)
4. Continuous distributions (Gaussian, Exponential, Beta, Dirichlet)
5. Joint, marginal, and conditional distributions
6. Expectation, variance, covariance matrix (always PSD)
7. Multivariate Gaussian — the Mahalanobis distance
8. Law of Large Numbers and Central Limit Theorem
9. MLE — derivation and connection to standard loss functions
10. Bayesian inference — prior, likelihood, posterior, MAP
11. Conjugate priors and closed-form posterior updates
12. The EM algorithm — E-step and M-step for GMMs
13. Variational inference and the ELBO (see [Information Theory](information-theory.md))
14. MCMC — Metropolis-Hastings, Hamiltonian Monte Carlo
