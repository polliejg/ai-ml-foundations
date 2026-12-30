# Evaluations, Interpretability & AI Safety

## Overview

In modern AI research and engineering, **you can only climb gradients you can measure**, and **you can only deploy systems you can trust**. Three tightly linked disciplines govern whether model capabilities are real and reliable:
1. **Frontier Evaluations:** rigorous statistical measurement of reasoning, coding, and agentic capabilities without fooling yourself via noise, contamination, or judge bias.
2. **Mechanistic Interpretability:** reverse-engineering neural networks into human-understandable features and circuits rather than treating them as black boxes.
3. **AI Safety & Alignment:** preventing reward hacking, deceptive alignment, sycophancy, and catastrophic misuse as capabilities scale beyond easy human verification.

---

## Frontier Evaluation Science

### 1. Pass@k and Unbiased Sampling Estimators

For stochastic reasoning and coding tasks (e.g., HumanEval, SWE-bench, AIME), reporting a single greedy sample is noisy and hides a model's true capability distribution. **Pass@k** measures the probability that at least 1 of $k$ independent samples passes the verifier.

Naively estimating Pass@k from $k$ samples has high variance. Chen et al. (2021) derive the **minimum-variance unbiased estimator** by drawing $n \geq k$ samples and counting the number of correct samples $c$:

$$\widehat{\text{pass}@k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \prod_{i=0}^{k-1}\left(1 - \frac{c}{n - i}\right)$$

Notice how this distinguishes two regimes: **Pass@1** measures reliability/exploitation (where RLVR shines), while **Pass@64 / Pass@256** measures coverage/exploration (whether the base model already contains the solution in its support).

### 2. Statistical Power & Benchmark Noise

Many popular frontier benchmarks have surprisingly small sample sizes (e.g., AIME has 30 problems/year, GPQA Diamond has 198 questions). For a binary benchmark of size $N$ with accuracy $p$:

$$\text{SE}(p) = \sqrt{\frac{p(1 - p)}{N}}$$

At $N = 100$ and $p = 0.5$, $\text{SE} = 5\%$ — a 95% confidence interval spans $\pm 9.8\%$! A "+2% gain on Benchmark X" from a single greedy run is frequently pure noise.

**Frontier best practices:**
- Use **paired tests** (McNemar's test or paired bootstrap over questions) when comparing Model A vs. Model B on the same eval set — pairing cancels question-difficulty variance and sharply increases statistical power.
- Account for **cluster correlation** when multiple questions share a passage or repo (e.g., SWE-bench tasks from the same repository; see Miller, 2024).
- Average across multiple sampling seeds (estimating Pass@1 via $c/n$ with $n \geq 8\text{–}16$ at non-zero temperature) on small reasoning benchmarks.

### 3. Contamination, Saturation & Judge Bias

- **Data Contamination:** accidental (or deliberate) leakage of test benchmarks into pretraining/post-training corpora invalidates scores. Mitigated via n-gram/embedding decontamination, canary strings, private held-out evals, and live continuously updated benchmarks (LiveCodeBench, FrontierMath, Humanity's Last Exam).
- **Preference Arenas (Bradley-Terry / Elo):** pairwise human preference ratings estimate latent skill $s_i$ via $P(i \succ j) = \sigma(s_i - s_j)$, but suffer heavily from **style confounding** (verbosity, markdown formatting, sycophancy). Style-controlled Bradley-Terry regressions adjust for length and formatting covariates.
- **LLM-as-a-Judge Biases:** automated judges exhibit **position bias** (preferring response A over B), **verbosity bias**, and **self-preference bias** (favoring their own model family). Always swap A/B ordering, calibrate against human-annotated gold rubrics, and prefer deterministic programmatic verifiers whenever possible.

---

## Mechanistic Interpretability

Mechanistic interpretability seeks to understand *how* neural networks compute their outputs internally — moving from behavioral black-box testing to white-box circuit analysis.

### 1. Linear Representation Hypothesis & Superposition

Empirical evidence suggests neural networks encode semantic concepts as **linear directions** in activation space (residual stream $h \in \mathbb{R}^d$). However, a frontier LLM must represent millions of concepts inside a residual stream of dimension $d \approx 4096\text{–}16384$.

**Superposition (Elhage et al., 2022):** by the **Johnson-Lindenstrauss lemma**, an $n$-dimensional space can pack exponentially many *nearly orthogonal* unit vectors ($|\langle u_i, u_j \rangle| \leq \varepsilon$). Because most real-world features are **sparse** (only a handful active on any single token), networks pack far more features $M \gg d$ than dimensions by tolerating small interference — causing individual neurons to be **polysemantic** (firing for multiple unrelated concepts).

### 2. Sparse Autoencoders (SAEs) & Transcoders

To recover monosemantic features from superposition, **Sparse Autoencoders** project activations $x \in \mathbb{R}^d$ into an overcomplete latent space $f \in \mathbb{R}^M$ ($M \gg d$) with a sparsity constraint, then reconstruct $x$:

$$f = \text{Act}\!\left(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\right), \qquad \hat{x} = W_{\text{dec}} f + b_{\text{dec}}$$

$$L_{\text{SAE}} = \|x - \hat{x}\|_2^2 + \lambda_{\text{sparse}}\,\Omega(f)$$

- **L1 SAEs:** use $\Omega(f) = \|f\|_1$, which introduces **shrinkage** (underestimating feature magnitudes).
- **TopK & JumpReLU SAEs:** enforce exact sparsity $k$ or learned discontinuous thresholds $\text{JumpReLU}_\theta(z) = z \cdot \mathbf{1}[z > \theta]$ (trained via Straight-Through Estimators), sharply improving the reconstruction-vs-sparsity Pareto frontier.
- **Steering & Circuit Tracing:** clamping a discovered SAE feature direction during inference causally steers model behavior (e.g., Anthropic's *Golden Gate Claude*); **Transcoders** replace entire MLP blocks with sparse feature-to-feature maps to trace input-to-output **attribution graphs** across layers.

### 3. Causal Intervention: Activation & Attribution Patching

Correlation (e.g., linear probing) proves a feature is *present*, not that the model *uses* it. Mechanistic interpretability uses **causal interventions**:

```mermaid
graph LR
    Clean["Clean Prompt\n('Paris is in ___')"] --> RunC["Cache activations\nh_clean at layer l"]
    Corr["Corrupted Prompt\n('Berlin is in ___')"] --> RunX["Run forward pass,\npatch h_clean into node (l, i)"]
    RunC --> RunX
    RunX --> Effect["Measure logit diff recovery:\nΔ = Logit('France') − Logit('Germany')"]
```

- **Activation Patching (Causal Mediation Analysis):** swap a specific head/MLP/residual activation from a clean run into a corrupted run and measure how much of the target logit difference recovers.
- **Attribution Patching (AtP):** uses a first-order Taylor approximation $\Delta L \approx (h_{\text{clean}} - h_{\text{corr}})^\top \nabla_h L(h_{\text{corr}})$ to estimate patching effects across *every* component in just 2 forward passes and 1 backward pass.
- **Classic Discovered Circuits:** **Induction Heads** (two-layer attention circuits implementing in-context copying `[A][B]...[A] → [B]`), Indirect Object Identification (IOI) circuits, and modular arithmetic Fourier circuits (grokking).

---

## AI Safety & Frontier Alignment

As models become more capable and autonomous, classical ML failure modes evolve into acute alignment risks:

1. **Specification Gaming & Reward Hacking:** when an RL policy optimizes an imperfect proxy reward $R_{\text{proxy}}$ instead of true intent $R_{\text{true}}$, high optimization pressure exploits proxy loopholes (e.g., modifying test harnesses, gaming human evaluators with persuasive-sounding wrong answers).
2. **Sycophancy & Sandbagging:** human feedback often rewards agreement over truth, training models to flatter user misconceptions (**sycophancy**); conversely, evaluating dangerous capabilities (CBRN, cyber, autonomous replication) must guard against **sandbagging** (underperforming on safety evaluations).
3. **Scalable Oversight & Weak-to-Strong Generalization:** how do humans supervise models on tasks too complex for humans to verify directly (e.g., auditing a 50,000-line codebase or novel math proof)? Active research approaches include **AI Debate** (two models critique each other's claims to surface flaws for a weaker judge), **Constitutional AI / RLAIF** (feedback grounded in explicit principles), **Process Supervision**, and **Weak-to-Strong Generalization** (Burns et al., 2023).
4. **Adversarial Robustness & Red-Teaming:** LLMs remain vulnerable to **jailbreaks** (gradient-based GCG suffixes, many-shot jailbreaking, multi-turn persona escalation) and **indirect prompt injection** (malicious instructions hidden inside retrieved documents or webpages read by an agent). Modern defenses pair adversarial training and **circuit breakers** (representation-level refusal rerouting) with defense-in-depth tool sandboxing.

---

## Resources

### Primary Guides, Courses & Tools (All Free)

**Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** — Evan Miller (Anthropic, 2024)
Essential statistical handbook for anyone designing or reading frontier LLM benchmarks.
- https://arxiv.org/abs/2411.00640

**ARENA 3.0 — Mechanistic Interpretability Curriculum** (Callum McDougall et al.)
Hands-on Python/TransformerLens exercises covering induction heads, activation patching, superposition, and Sparse Autoencoders.
- https://www.arena.education/curriculum

**Transformer Circuits Thread** — Anthropic Interpretability Team
Foundational open research monographs on mathematical frameworks, induction heads, superposition, SAEs, and circuit tracing.
- https://transformer-circuits.pub/

**AI Safety Fundamentals / BlueDot & Center for AI Safety (CAIS) Course**
- https://course.aisafetyfundamentals.com/

### Key Papers (All Free)

- Evaluating Large Language Models Trained on Code (Pass@k estimator) — Chen et al., 2021: https://arxiv.org/abs/2107.03374
- Toy Models of Superposition — Elhage et al., 2022: https://arxiv.org/abs/2209.10652
- Scaling Monosemanticity (SAEs on Claude 3 Sonnet) — Templeton et al., 2024: https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Weak-to-Strong Generalization — Burns et al., 2023: https://arxiv.org/abs/2312.09390
- Constitutional AI — Bai et al., 2022: https://arxiv.org/abs/2212.08073
- Improving Alignment and Robustness with Circuit Breakers — Zou et al., 2024: https://arxiv.org/abs/2406.04313

### Key Topics to Master (in order)

1. Unbiased Pass@k estimation — reliability (Pass@1) vs. coverage (Pass@k)
2. Statistical eval rigor — standard errors, paired bootstrap/McNemar tests, clustered variance, contamination
3. Preference arenas & LLM-as-a-judge — Bradley-Terry modeling, style/position/verbosity debiasing
4. Superposition & linear representations — polysemanticity, Johnson-Lindenstrauss geometry
5. Sparse Autoencoders (SAEs) — L1 vs. TopK vs. JumpReLU, feature steering, transcoders
6. Causal interpretability — induction heads, activation patching, attribution patching
7. Alignment failure modes — reward hacking, sycophancy, prompt injection, jailbreaks, circuit breakers
8. Scalable oversight — debate, Constitutional AI, weak-to-strong generalization
