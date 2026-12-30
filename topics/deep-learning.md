# Deep Learning

## Overview

Deep learning is the study and application of neural networks with many layers (hence "deep"). It is not a departure from the mathematics in this guide — it is their convergence. Linear algebra provides the matrix operations; calculus provides backpropagation; probability provides the loss functions; optimization provides the training algorithms. What makes deep learning powerful is that composing many learned linear maps with nonlinearities creates function approximators of extraordinary expressive capacity.

---

## The Mathematics

### Universal Approximation

The **Universal Approximation Theorem** (Cybenko 1989, Hornik 1991): a feedforward network with a single hidden layer of sufficient width can approximate any continuous function on a compact subset of $\mathbb{R}^n$ to arbitrary precision, given a non-polynomial activation function.

The theorem guarantees *existence* of such an approximation — not that gradient descent will find it. Depth provides qualitatively different expressivity: deep networks can represent functions requiring exponentially wider shallow networks (Montufar et al., 2014), particularly functions with hierarchical compositional structure.

### Forward Pass

A feedforward network with $L$ layers computes:

$$a^0 = x, \qquad z^l = W^l a^{l-1} + b^l, \qquad a^l = f(z^l), \qquad \hat{y} = a^L$$

where $W^l \in \mathbb{R}^{d_l \times d_{l-1}}$ is the weight matrix of layer $l$ and $f$ is the activation applied elementwise. The full forward pass is a composition of affine maps and pointwise nonlinearities.

### Backpropagation

> 📺 **Visual intuition:** [3Blue1Brown — Backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus)

Backpropagation is the chain rule applied to the computation graph of the forward pass. Define the error signal at layer $l$:

$$\delta^L = \frac{\partial L}{\partial z^L} \qquad \text{(output layer)}$$

$$\delta^l = \left(W^{l+1\top} \delta^{l+1}\right) \odot f'(z^l) \qquad \text{(propagate backward)}$$

The weight gradients follow:

$$\frac{\partial L}{\partial W^l} = \delta^l (a^{l-1})^\top, \qquad \frac{\partial L}{\partial b^l} = \delta^l$$

Without backprop, computing all gradients via finite differences would require $O(n)$ forward passes for $n$ parameters. Backprop computes all gradients in $O(1)$ forward passes — same order of cost as a single forward evaluation.

**For softmax + cross-entropy:** the output error simplifies beautifully to $\delta^L = \hat{y} - y$ (predicted minus one-hot true).

**Vanishing gradients:** $\delta^l = (W^{l+1\top}\delta^{l+1}) \odot f'(z^l)$. If $\|f'\| < 1$ consistently (as with sigmoid, where $\max \sigma'(z) = 0.25$), error signals shrink exponentially with depth. Remedies: ReLU activations, residual connections, careful initialization.

### Initialization

**Xavier / Glorot:** for $n_{\text{in}}$ input units and $n_{\text{out}}$ output units:

$$W \sim \text{Uniform}\!\left(-\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}},\; \sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}\right)$$

Derived by requiring that variance of activations and gradients is preserved across layers (for linear/tanh activations).

**He / Kaiming:** for ReLU networks (ReLU kills half of gradients on average, halving the effective fan-in):

$$W \sim \mathcal{N}\!\left(0,\; \frac{2}{n_{\text{in}}}\right)$$

### Normalization Layers

**Batch Normalization:** for mini-batch $\{x_i\}$ of size $m$:

$$\mu_B = \frac{1}{m}\sum_i x_i, \qquad \sigma^2_B = \frac{1}{m}\sum_i (x_i - \mu_B)^2$$

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma^2_B + \varepsilon}}, \qquad y_i = \gamma\hat{x}_i + \beta$$

$\gamma, \beta$ are learnable. At test time, running statistics accumulated during training replace $\mu_B$ and $\sigma^2_B$.

**Layer Normalization:** normalize across the feature dimension for each sample independently — not across the batch. Does not depend on batch size; preferred for sequence models.

**RMSNorm (Root Mean Square Normalization):** drops mean-centering and normalizes solely by root-mean-square magnitude:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot g$$

Standard in modern frontier LLMs (Llama, Gemma, DeepSeek, Qwen) — matches or improves LayerNorm stability with lower memory traffic.

### Dropout

During training: zero each activation with probability $p$. At test time: multiply activations by $(1-p)$ (or use inverted dropout: divide by $(1-p)$ during training):

$$\tilde{a}^l = \text{mask} \odot a^l, \qquad \text{mask}_i \sim \text{Bernoulli}(1-p)$$

Trains an implicit ensemble of $2^d$ thinned networks sharing parameters. Theoretically connected to variational Bayes (Gal & Ghahramani, 2016): dropout at test time provides approximate Bayesian uncertainty estimates.

---

## Key Architectures

### Convolutional Neural Networks (CNNs)

> 📺 **Visual intuition:** [3Blue1Brown — But what is a convolution?](https://www.3blue1brown.com/lessons/convolutions)

A 2D convolution of input $X \in \mathbb{R}^{H \times W \times C}$ with kernel $K \in \mathbb{R}^{F \times F \times C \times C'}$:

$$Y[h, w, c'] = \sum_j \sum_k \sum_c K[j, k, c, c'] \cdot X[h+j, w+k, c]$$

**Weight sharing:** the same kernel applies at every spatial position — a strong inductive bias encoding translation equivariance. Parameters per conv layer: $F \times F \times C \times C'$, independent of $H$ and $W$.

**Residual connections (ResNet, 2015):**

$$y = F(x, \{W_i\}) + x$$

```mermaid
graph TD
    X["Input x"] --> F["F(x)\n2 conv layers + BN + ReLU"]
    X --> Add[" + "]
    F --> Add
    Add --> Out["F(x) + x\n(ReLU)"]
```

The layer need only learn the **residual** $F(x) = y - x$ — correcting small errors rather than representing the full transformation. The identity skip connection provides a direct gradient pathway: $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\left(\frac{\partial F}{\partial x} + I\right)$. The identity term $I$ prevents gradient vanishing even at 100+ layers.

### Recurrent Neural Networks (RNNs) and LSTMs

For sequential input $x_1, \ldots, x_T$, an RNN maintains hidden state $h_t$:

$$h_t = f(W_h h_{t-1} + W_x x_t + b)$$

**LSTMs** replace the simple hidden state with a cell state $c_t$ and gating mechanisms that provide an additive update path (analogous to ResNet's skip connection):

$$f_t = \sigma(W_f[h_{t-1}, x_t] + b_f) \qquad \text{(forget gate)}$$

$$i_t = \sigma(W_i[h_{t-1}, x_t] + b_i), \quad \tilde{c}_t = \tanh(W_c[h_{t-1}, x_t] + b_c)$$

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \qquad \text{(additive cell update — gradient highway)}$$

$$o_t = \sigma(W_o[h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(c_t)$$

### Transformers

> 📺 **Visual intuition:** [3Blue1Brown — Attention in transformers](https://www.3blue1brown.com/lessons/attention) | [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)

**Scaled Dot-Product Attention:**

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$Q, K \in \mathbb{R}^{n \times d_k}$ (queries and keys), $V \in \mathbb{R}^{n \times d_v}$ (values). Each entry of $QK^\top/\sqrt{d_k}$ is a compatibility score between a query and a key; softmax converts these to attention weights; the output is a weighted sum of values.

**Modern Pre-Norm Transformer Block (Llama / Gemma / Qwen / DeepSeek style):**

```mermaid
graph TD
    X["Input x"] --> LN1["RMSNorm"]
    LN1 --> MHA["Multi-Head / GQA\nSelf-Attention\n(+ RoPE, QK-Norm)"]
    MHA --> Add1[" + "]
    X --> Add1
    Add1 --> LN2["RMSNorm"]
    LN2 --> FFN["SwiGLU FFN\nd → (8/3)d → d"]
    FFN --> Add2[" + "]
    Add1 --> Add2
    Add2 --> Out["Output"]
```

$$x \leftarrow x + \text{Attention}(\text{RMSNorm}(x))$$

$$x \leftarrow x + \text{SwiGLU}(\text{RMSNorm}(x))$$

where modern LLMs replace the original 2017 ReLU FFN and sinusoidal embeddings with four standard upgrades:

1. **Pre-Norm (instead of Post-Norm):** placing normalization on the residual branch before attention/FFN keeps an unobstructed identity gradient path through the residual stream, enabling stable training of 100+ layer transformers without delicate warmup hacks.
2. **SwiGLU Gated FFN:** replaces $W_2\,\text{ReLU}(W_1 x + b_1) + b_2$ with a multiplicative gate (typically no bias, hidden dim $\approx \frac{8}{3}d$ to match parameter count):
   $$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$
3. **RoPE (Rotary Position Embedding):** replaces additive sinusoidal encodings ($\text{PE}(\text{pos}, 2i) = \sin(\text{pos}/10000^{2i/d})$) by rotating each 2D pair of dimensions in $Q$ and $K$ by angle $m\theta_i$ (where $\theta_i = \text{base}^{-2i/d}$). Because $R_m^\top R_n = R_{n-m}$, the attention logit $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ depends strictly on **relative position** $(n - m)$ and extends cleanly to long contexts via frequency scaling (e.g., YaRN).
4. **QK-Norm:** applies RMSNorm to queries and keys before the dot product to prevent attention logit growth and entropy collapse at large scale.

For hardware-efficient attention (FlashAttention, GQA, MLA), MoE layers, and hybrid SSM architectures, see [Frontier Research](frontier-research.md), [ML Systems & Hardware](ml-systems-and-hardware.md), and [Scaling & Training Dynamics](scaling-and-training-dynamics.md).

---

## Resources

### Primary Courses

**MIT 6.S191 — Introduction to Deep Learning**
- https://introtodeeplearning.com/
- Level: Undergraduate | Lecture videos and lab notebooks free, updated yearly

**Stanford CS230 — Deep Learning**
- https://cs230.stanford.edu/
- Level: Undergraduate/Graduate

### Textbooks (Free)

**Deep Learning** — Goodfellow, Bengio, Courville
- Free HTML: http://www.deeplearningbook.org/

**Dive Into Deep Learning (D2L)**
- https://d2l.ai/

### Practical

**fast.ai — Practical Deep Learning for Coders**
- https://course.fast.ai/

### Key Topics to Master (in order)

1. Forward pass — matrix multiplications as linear maps, nonlinearities
2. Backpropagation — chain rule on a computation graph, $\delta$ error signals
3. Vanishing and exploding gradients — causes and remedies
4. Initialization — Xavier and He, derivations from variance analysis
5. Activation functions — sigmoid, tanh, ReLU, GELU — trade-offs
6. Batch normalization and layer normalization — what they normalize and why
7. Dropout — regularization effect, test-time behavior, approximate Bayes
8. CNNs — convolution as linear operator, weight sharing, receptive field, ResNets
9. RNNs and LSTMs — BPTT, gating, additive cell update as gradient highway
10. Attention — scaled dot-product, Q/K/V formulation, causal masking, KV caching
11. Modern Transformers — Pre-Norm, RMSNorm, SwiGLU, RoPE, QK-Norm, GQA
12. Modern training — WSD & cosine schedules, gradient clipping, BF16/FP8 mixed precision, $\mu$P
