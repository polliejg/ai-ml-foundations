# Information Theory

## Overview

Information theory, developed by Claude Shannon in 1948, is the mathematical study of information, communication, and compression. For ML, it provides a principled language for measuring uncertainty, defining loss functions, quantifying what a model has learned, and designing compression schemes. Concepts like entropy, cross-entropy, and KL divergence appear throughout deep learning — often without the practitioner realizing they are doing information theory.

---

## The Mathematics

### Entropy

The **entropy** of a discrete random variable $X$ with PMF $p(x)$:

$$H(X) = -\sum_x p(x)\log p(x) = \mathbb{E}[-\log p(X)]$$

(where $0 \log 0 = 0$ by convention). Using $\log_2$, entropy is measured in **bits**; using $\ln$, in **nats**.

Entropy measures the average **surprise** (uncertainty) of $X$. If $p(x) = 1$ for some $x$: $H(X) = 0$ — no surprise. If $X$ is uniform over $k$ values: $H(X) = \log_2 k$ — maximum entropy.

**Key properties:**
- $H(X) \geq 0$, with equality iff $X$ is deterministic
- $H(X) \leq \log|\mathcal{X}|$, with equality iff $X$ is uniform (maximum entropy principle)
- **Chain rule:** $H(X, Y) = H(X) + H(Y \mid X)$

**Differential entropy** (continuous variables):

$$h(X) = -\int p(x)\log p(x)\,dx$$

The **Gaussian maximizes differential entropy** among all distributions with fixed variance: $h(\mathcal{N}(\mu,\sigma^2)) = \frac{1}{2}\log(2\pi e\sigma^2)$. This extremal property makes the Gaussian the "most uncertain" distribution given a variance constraint.

### KL Divergence

The **Kullback-Leibler divergence** from $q$ to $p$:

$$\text{KL}(p \| q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = \mathbb{E}_p\left[\log\frac{p(X)}{q(X)}\right]$$

**Properties:**
- **Non-negative:** $\text{KL}(p \| q) \geq 0$, with equality iff $p = q$ a.e. (Gibbs' inequality / Jensen's inequality)
- **Asymmetric:** $\text{KL}(p \| q) \neq \text{KL}(q \| p)$ in general — not a metric
- **Infinite:** if $\exists\, x$ with $p(x) > 0$ and $q(x) = 0$, then $\text{KL}(p \| q) = \infty$

Interpretation: $\text{KL}(p \| q)$ is the extra bits needed to encode samples from $p$ using a code optimized for $q$, compared to using the optimal code for $p$.

**Forward vs. Reverse KL:**
- **Forward KL** $\text{KL}(p \| q)$: forces $q$ to cover the support of $p$ (mass-covering / mean-seeking)
- **Reverse KL** $\text{KL}(q \| p)$: forces $q$ to stay within $p$'s support (mode-seeking)

These lead to qualitatively different approximations in variational inference.

### Cross-Entropy

The **cross-entropy** of $q$ relative to $p$:

$$H(p, q) = -\sum_x p(x)\log q(x) = \mathbb{E}_p[-\log q(X)]$$

**Decomposition:**

$$H(p, q) = H(p) + \text{KL}(p \| q)$$

Cross-entropy $=$ entropy of $p$ $+$ extra cost from using $q$ instead of $p$. When $p$ is the true data distribution and $q$ is our model, minimizing $H(p, q)$ over the model parameters is equivalent to minimizing $\text{KL}(p \| q)$ (since $H(p)$ is fixed with respect to model parameters).

### Mutual Information

$$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y)$$

Equivalently: $I(X; Y) = \text{KL}(p(x,y) \| p(x)p(y))$ — the KL divergence between the joint and the product of marginals.

```mermaid
graph TD
    HX["H(X)"]
    HY["H(Y)"]
    HXY["H(X,Y)\n(joint entropy)"]
    HXgY["H(X|Y)\n(conditional)"]
    HYgX["H(Y|X)\n(conditional)"]
    IXY["I(X;Y)\n(mutual information)"]

    HX --- IXY
    HX --- HXgY
    HY --- IXY
    HY --- HYgX
    HXY --- HXgY
    HXY --- HYgX
    HXY --- IXY
```

**Properties:**
- $I(X; Y) \geq 0$, with equality iff $X \perp Y$
- $I(X; X) = H(X)$ — a variable contains its own full entropy of information
- **Data processing inequality:** for a Markov chain $X \to Y \to Z$: $I(X; Z) \leq I(X; Y)$. Processing cannot create information.

### The Source Coding Theorem

Shannon's source coding theorem: the minimum average code length to encode samples from a source with entropy $H(X)$ is exactly $H(X)$ bits per symbol. No lossless code can do better; Huffman coding achieves this bound.

### Jensen-Shannon Divergence

$$\text{JS}(p, q) = \frac{1}{2}\text{KL}(p \| m) + \frac{1}{2}\text{KL}(q \| m), \qquad m = \frac{p+q}{2}$$

Symmetric, bounded in $[0, \log 2]$. The square root $\sqrt{\text{JS}(p,q)}$ is a proper metric. Used in the theory of GANs.

### Fisher Information

The **Fisher information matrix** $I(\theta) \in \mathbb{R}^{d \times d}$ for parametric model $p(x;\,\theta)$:

$$I(\theta)_{ij} = \mathbb{E}\!\left[\frac{\partial \log p(X;\,\theta)}{\partial \theta_i} \cdot \frac{\partial \log p(X;\,\theta)}{\partial \theta_j}\right] = -\mathbb{E}\!\left[\frac{\partial^2 \log p(X;\,\theta)}{\partial \theta_i \partial \theta_j}\right]$$

$I(\theta)$ defines a Riemannian metric on the space of probability distributions — the **Fisher-Rao metric**. The natural gradient $I(\theta)^{-1}\nabla L$ is steepest descent on the statistical manifold, invariant to reparameterization. Appears in the Cramér-Rao lower bound: $\text{Var}(\hat{\theta}) \geq I(\theta)^{-1}$.

---

## Relevance to AI and Machine Learning

### Cross-Entropy Loss

The most widely used loss function in classification:

$$L = -\frac{1}{n}\sum_i \sum_k y_{ik}\log \hat{y}_{ik}$$

where $y_{ik} \in \{0,1\}$ is the true one-hot label and $\hat{y}_{ik}$ is the model's predicted probability. This is exactly minimizing $H(p_{\text{data}}, p_{\text{model}})$, equivalently $\text{KL}(p_{\text{data}} \| p_{\text{model}})$.

**Why cross-entropy, not MSE, for classification?**

The gradient of cross-entropy with softmax output is $\frac{\partial L}{\partial z_i} = \hat{y}_i - y_i$ — clean and never saturates. The MSE gradient involves $\sigma'(z)$, which is tiny when the model is confidently wrong, causing slow learning.

### KL Divergence in VAEs

The ELBO objective:

$$\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction}} - \underbrace{\text{KL}(q_\phi(z|x) \| p(z))}_{\text{regularization}}$$

The KL term prevents the encoder from memorizing individual inputs by forcing the posterior toward the prior $\mathcal{N}(0,I)$. For Gaussian $q$, the KL has the closed form:

$$\text{KL}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(0, I)) = \frac{1}{2}\sum_j\left(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\right)$$

### KL Divergence in Reinforcement Learning (PPO and RLHF)

**PPO (Proximal Policy Optimization):** prevents destabilizing policy updates by implicitly limiting how much the policy can change per step.

**RLHF reward:** the fine-tuning objective for aligned LLMs includes a KL penalty:

$$R(x, y) = R_{\text{human}}(x, y) - \beta \cdot \text{KL}(\pi_\theta(\cdot \mid x) \| \pi_{\text{ref}}(\cdot \mid x))$$

$\beta$ controls the tradeoff between following human feedback and staying close to the reference model (preventing reward hacking).

### Information Theory and GANs

At the optimal discriminator, the GAN generator objective reduces to minimizing:

$$2 \cdot \text{JS}(p_{\text{data}} \| p_G) - \log 4$$

**Wasserstein GAN** replaces JS divergence with the Wasserstein-1 distance, which provides smoother, more meaningful gradients when the data and generator distributions have non-overlapping support.

### Mutual Information in Representation Learning

**Contrastive learning (SimCLR, MoCo, CLIP):** the InfoNCE loss provides a lower bound on mutual information between positive pairs ($z, z^+$) given $n$ candidates (1 positive and $n - 1$ negatives):

$$L_{\text{InfoNCE}} = -\mathbb{E}\!\left[\log\frac{e^{f(x)^\top f(x^+)/\tau}}{\sum_{j=1}^n e^{f(x)^\top f(x_j)/\tau}}\right] \geq \log n - I(z; z^+) \iff I(z; z^+) \geq \log n - L_{\text{InfoNCE}}$$

Minimizing $L_{\text{InfoNCE}}$ maximizes this lower bound on $I(z; z^+)$, pulling representations of positive views together while pushing negatives apart.

**Information Bottleneck:** a good representation $Z$ of input $X$ for predicting $Y$ should:

$$\max I(Z; Y) - \beta\, I(X; Z)$$

Compress $X$ (minimize $I(X;Z)$) while preserving task-relevant information (maximize $I(Z;Y)$). Provides a principled theory of what representations neural networks should learn.

### Perplexity in Language Models

$$\text{PP}(p_{\text{data}}, p_{\text{model}}) = \exp(H(p_{\text{data}}, p_{\text{model}})) = \exp(\text{cross-entropy loss})$$

Perplexity of $k$ means the model is as uncertain per token as a uniform distribution over $k$ options. It is the standard evaluation metric for language models — lower is better.

### Entropy in Decision Trees

**Information gain** for splitting on attribute $A$:

$$\text{IG}(X, A) = H(X) - H(X \mid A) = I(X; A)$$

Choose the attribute that maximizes mutual information with the target — the criterion used by ID3 and C4.5. Gini impurity $= 1 - \sum_k p_k^2$ approximates entropy and is used by CART.

---

## Resources

### Primary Course

**MIT 6.441 — Information Theory**
Rigorous graduate treatment covering all foundational topics with modern extensions.
- https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/
- Level: Graduate | Prerequisites: Probability, linear algebra

### Textbooks

**Information Theory, Inference, and Learning Algorithms** — David MacKay
Excellent free reference covering connections to ML and Bayesian inference.
- Free PDF: http://www.inference.org.uk/mackay/itila/book.html

**Information Theory: From Coding to Learning** — Yury Polyanskiy & Yihong Wu
Modern graduate textbook (the text used for MIT 6.441), covering f-divergences, finite-blocklength theory, and statistical estimation.
- Free official PDF: https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf

### Key Topics to Master (in order)

1. Entropy — discrete and differential, joint entropy, conditional entropy, chain rule
2. KL divergence — properties, asymmetry, forward vs. reverse (mean-seeking vs. mode-seeking)
3. Cross-entropy — decomposition as $H(p) + \text{KL}(p \| q)$, ML applications
4. Mutual information — properties, data processing inequality
5. Shannon's source coding theorem — Huffman coding achieves $H(X)$
6. Jensen-Shannon divergence — symmetrized, bounded, connection to GANs
7. Fisher information — connection to KL, Cramér-Rao bound, natural gradient
8. Cross-entropy loss derivation from MLE
9. ELBO and KL in variational inference / VAEs
10. Information gain in decision trees
11. Perplexity in language models
12. Information Bottleneck principle
