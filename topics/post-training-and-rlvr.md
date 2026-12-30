# Post-Training, RLVR & Agents

## Overview

Pretraining produces a base model capable of completing text, not a reliable reasoner, coder, or assistant. **Post-training** has grown from a lightweight alignment polish into a core compute and research pillar of modern AI — transforming base models via **Supervised Fine-Tuning (SFT)**, **Preference Optimization (RLHF / DPO)**, **Reinforcement Learning with Verifiable Rewards (RLVR / GRPO)**, and **Multi-Turn Agentic RL** in executable environments.

```mermaid
graph LR
    Base["Base LLM\n(Pretrained + Mid-trained)"] --> SFT["Stage 1: SFT / Cold-Start\nInstruction following,\nformat, seed reasoning"]
    SFT --> RLVR["Stage 2: RLVR (GRPO / RLOO)\nMath, code, logic\nProgrammatic verifiers"]
    RLVR --> Pref["Stage 3: Preference & Safety\nRLHF / DPO / Rubrics\nStyle, helpfulness, safety"]
    Pref --> Agent["Stage 4: Multi-Turn Agentic RL\nTool use, bash/code sandboxes,\nsearch & long-horizon tasks"]
```

---

## Supervised Fine-Tuning (SFT) & Distillation

SFT trains the base model on curated `(prompt, response)` demonstrations by masking loss on prompt tokens and minimizing cross-entropy strictly on assistant response tokens:

$$L_{\text{SFT}}(\theta) = -\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{SFT}}}\!\left[\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

- **Quality and diversity dominate volume:** thousands of clean, diverse trajectories often outperform millions of noisy demonstrations.
- **Rejection Sampling / Distillation (RFT):** sample $K$ trajectories from a strong teacher or reasoning model, keep only verified correct trajectories, and SFT a smaller/base student on them (e.g., DeepSeek-R1-Distill).
- **The SFT ceiling:** SFT teaches imitation ("behavioral cloning"), which suffers from **exposure bias** and cannot surpass its demonstration distribution on novel multi-step problems — motivating online RL.

---

## Preference Optimization: RLHF (PPO) vs. DPO

For open-ended tasks without deterministic ground truth (writing, nuance, safety), post-training pipelines learn from pairwise human or AI preference data $(x, y_w \succ y_l)$:

### 1. Online RLHF (PPO)
1. Train a Bradley-Terry reward model $R_\phi(x, y)$ on preference pairs.
2. Optimize $\pi_\theta$ online against $R_\phi$ with a per-token KL penalty toward $\pi_{\text{ref}}$:
   $$\max_\theta\, \mathbb{E}_{x, y \sim \pi_\theta}\!\left[R_\phi(x, y) - \beta\, \text{KL}(\pi_\theta(\cdot \mid x) \| \pi_{\text{ref}}(\cdot \mid x))\right]$$
3. Compute token-level advantages via **GAE (Generalized Advantage Estimation)** using a learned critic $V_\psi(s_t)$.

### 2. Offline Direct Preference Optimization (DPO)
Substitutes the closed-form KL-regularized optimal policy directly into Bradley-Terry (see [Frontier Research](frontier-research.md) for the full derivation):

$$L_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

**Online vs. Offline Tradeoff:** DPO is cheap and stable, but strictly **off-policy** — as $\pi_\theta$ drifts away from the dataset distribution, it can simultaneously push down probabilities of *both* $y_w$ and $y_l$ (while maintaining their gap) and fails to correct errors it generates on-policy. Online RL (iterative DPO, PPO, GRPO) consistently outperforms pure offline DPO at frontier scale.

---

## RL with Verifiable Rewards (RLVR) & GRPO

### Why Verifiable Rewards Changed the Frontier

Learned neural reward models are vulnerable to **reward hacking**: under strong RL optimization pressure, policies find adversarial phrasing, verbosity, or formatting artifacts that score high on $R_\phi$ while degrading true quality (Goodhart's Law).

**RLVR** replaces the learned reward model with deterministic, programmatic **verifiers** $r(x, y) \in \{0, 1\}$:
- **Math:** symbolic equivalence checking (`SymPy` / rule-based final-answer parsers)
- **Software Engineering:** executing unit test suites inside isolated containers
- **Formal Reasoning:** proof checkers (Lean 4, Isabelle)
- **Structured Tasks:** schema validators, constraint checkers, SQL/API execution

Because the verifier cannot be easily fooled by stylistic tricks, online RL compute can be scaled by orders of magnitude, eliciting **emergent long-horizon reasoning** (self-verification, backtracking, subgoal decomposition, "aha moments") directly inside the model's chain of thought (o1/o3, DeepSeek-R1).

### GRPO (Group Relative Policy Optimization)

Training a separate value network (critic) $V_\psi$ as large as the policy (e.g., 671B parameters) doubles memory cost and introduces severe credit-assignment noise when rewards arrive only at the final token of a 16K-token reasoning trace.

**GRPO (Shao et al., 2024; DeepSeek-R1)** eliminates the critic entirely by sampling a **group of $G$ completions** $\{o_1, \ldots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ for each prompt $q$, scoring each with the verifier $\{r_1, \ldots, r_G\}$, and computing the **group-relative advantage**:

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \ldots, r_G\})}{\text{std}(\{r_1, \ldots, r_G\}) + \varepsilon}$$

The same scalar advantage $\hat{A}_i$ is assigned to every token $t$ in completion $o_i$. The GRPO objective maximizes:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q,\, \{o_i\} \sim \pi_{\text{old}}}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left(\min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_i\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right)\right]$$

where $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})}$ is the token importance ratio.

### Unbiased Non-Negative KL Estimator (Schulman $k_3$)

GRPO computes the per-token KL penalty using John Schulman's low-variance, guaranteed non-negative estimator:

$$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \approx \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1 \geq 0$$

Unlike the naive estimator $\log \frac{\pi_\theta}{\pi_{\text{ref}}}$ (which can be negative on individual samples and has high variance), $k_3$ is non-negative for every token by the inequality $e^u - u - 1 \geq 0$ and unbiased in expectation under $\pi_\theta$.

### Modern RLVR Refinements (RLOO, Dr. GRPO, DAPO)

Subsequent work quickly identified subtle mathematical biases in vanilla GRPO:
- **RLOO (REINFORCE Leave-One-Out):** uses leave-one-out baseline $b_i = \frac{1}{G-1}\sum_{j \neq i} r_j$ with **no std division** — strictly unbiased and avoids overweighting prompts with tiny reward variance.
- **Dr. GRPO (Liu et al., 2025):** removes two biases in vanilla GRPO:
  1. Dividing by $|o_i|$ creates a **length bias** (for negative advantages $\hat{A}_i < 0$, longer wrong answers get *smaller* per-token penalties than short wrong answers, encouraging rambling!). Replacing $1/|o_i|$ with a fixed constant $1/L_{\max}$ or token-level global averaging fixes this.
  2. Dividing by $\text{std}(r)$ overweights very easy/very hard prompts where almost all $G$ samples agree.
- **DAPO (Yu et al., 2025) & Clip-Higher:** uses asymmetric clipping ($\epsilon_{\text{high}} > \epsilon_{\text{low}}$, e.g., $0.28$ vs. $0.20$) so low-probability exploratory tokens can increase in probability without getting clipped, preventing **entropy collapse** during long RL runs; also filters out prompt groups with zero reward variance ("dynamic sampling") since they contribute zero gradient.

---

## RL Training Dynamics & Failure Modes

Scaling RLVR requires monitoring metrics distinct from pretraining:

1. **Entropy Collapse:** as the policy sharpens onto a few reasoning templates, token entropy $H(\pi_\theta)$ drops toward zero and exploration halts. Mitigated by Clip-Higher, mild entropy bonuses, removing or lowering KL $\beta$ when shifting far from base behavior, and diverse prompt curricula.
2. **Zero-Gradient Batches:** if a prompt is too easy (all $G$ rollouts pass) or too hard (all $G$ rollouts fail), $\hat{A}_i = 0$ for every sample. Online **curriculum filtering** keeps prompts in the sweet spot ($0.1 < \text{pass rate} < 0.9$).
3. **Length Explosion & Truncation:** models learn that thinking longer increases accuracy until responses hit `max_tokens` and get truncated with zero reward. Soft length penalties and careful overlong-masking (masking out truncated trajectories rather than punishing them identically to wrong answers) stabilize length growth.
4. **Reward Hacking Even With Verifiers:** models can hardcode visible test cases, modify test files in bash environments, or exploit float-rounding loopholes in math parsers — requiring hidden held-out tests, strict sandbox isolation, and anti-hacking audits.

---

## Distributed Async RL Infrastructure

Unlike supervised pretraining, online RL alternates between **two radically different workloads**:
1. **Rollout Generation (Inference):** autoregressive decoding of thousands of long (4K–32K token) trajectories — memory-bandwidth-bound, best executed on inference engines (vLLM / SGLang) with PagedAttention and FP8 KV caches.
2. **Policy Update (Training):** compute-bound forward/backward pass over collected trajectories using FSDP/Megatron.

```mermaid
graph LR
    subgraph Rollout["Inference Pool (vLLM / SGLang)"]
        Gen["Generate G rollouts/prompt\n(Memory-bandwidth bound)"]
    end
    subgraph Env["Verifier / Sandbox Pool (CPUs)"]
        Ver["Run unit tests, math parser,\nbash/tool environments"]
    end
    subgraph Train["Training Pool (FSDP / Megatron)"]
        Upd["Compute logprobs, advantages,\nGRPO/PPO backward pass"]
    end

    Gen -->|"Trajectories"| Ver
    Ver -->|"Rewards rᵢ"| Upd
    Upd -->|"Weight Sync (Broadcast / RDMA)"| Gen
```

- **Synchronous RL:** rollout workers sit idle during training, and training GPUs sit idle waiting for the single longest tail trajectory (**straggler bottleneck**).
- **Asynchronous / Off-Policy RL:** decouples inference and training GPU pools into continuous pipelines; weights sync asynchronously every $k$ steps. Because rollouts are generated by slightly stale policy $\pi_{\text{behavior}} \neq \pi_{\theta}$, importance sampling ratios $\rho_{i,t}$ and staleness bounds (e.g., dropping trajectories older than $\Delta$ steps or applying truncated IS / V-trace) maintain stability.

---

## Multi-Turn Agentic RL & Tool Use

Frontier models increasingly operate as **multi-turn agents** interacting with external environments (bash terminals, code repositories, web browsers, search APIs):
- **Trajectory Structure:** alternating model generation tokens (`assistant` thoughts + tool calls) and environment observation tokens (`tool_response` stdout, test outputs, web pages).
- **Observation Masking:** compute policy gradients and KL penalties **strictly on model-generated tokens** — mask out environment observation tokens so the policy is not penalized for stochastic environment outputs!
- **Environment Engineering:** building fast, deterministic, reproducible, secure container pools (thousands of parallel sandboxes for SWE-bench / coding / computer-use tasks) is one of the highest-leverage engineering challenges in agentic RL.

---

## Resources

### Primary Courses & Open Implementations (All Free)

**Stanford CS336 — Alignment & RLVR Module**
- https://stanford-cs336.github.io/

**RLHF Book** — Nathan Lambert
Comprehensive, continuously updated free textbook covering SFT, reward modeling, PPO, DPO, GRPO, RLVR, and post-training engineering.
- https://rlhfbook.com/

**veRL (Volcano Engine RL) & OpenRLHF**
Open-source reference implementations of hybrid-engine distributed PPO/GRPO/RLOO pairing vLLM/SGLang with FSDP/Megatron.
- https://github.com/volcengine/verl
- https://github.com/OpenRLHF/OpenRLHF

### Key Papers (All Free)

- DeepSeekMath (GRPO) — Shao et al., 2024: https://arxiv.org/abs/2402.03300
- DeepSeek-R1 (Incentivizing Reasoning Capability via RLVR) — DeepSeek-AI, 2025: https://arxiv.org/abs/2501.12948
- DPO — Rafailov et al., 2023: https://arxiv.org/abs/2305.18290
- Back to Basics: Revisiting REINFORCE Style Optimization (RLOO) — Ahmadian et al., 2024: https://arxiv.org/abs/2402.14740
- Understanding R1-Zero-Like Training (Dr. GRPO) — Liu et al., 2025: https://arxiv.org/abs/2503.20783
- DAPO (Open-Source LLM RL System at Scale) — Yu et al., 2025: https://arxiv.org/abs/2503.14476
- Approximating KL Divergence (Schulman $k_1, k_2, k_3$ estimators) — John Schulman: http://joschu.net/blog/kl-approx.html

### Key Topics to Master (in order)

1. SFT & rejection sampling — prompt masking, distillation vs. online RL ceiling
2. RLHF (PPO) vs. DPO — Bradley-Terry, closed-form DPO derivation, on-policy vs. off-policy tradeoffs
3. RLVR & verifiable reward design — math/code/formal verifiers vs. learned reward models
4. GRPO math — group-relative advantage, clipped importance ratio, Schulman $k_3$ KL estimator
5. GRPO failure modes & fixes — length bias (Dr. GRPO), variance bias (RLOO), entropy collapse (DAPO Clip-Higher)
6. Distributed RL systems — separating vLLM/SGLang rollouts from FSDP/Megatron training, weight sync, async staleness
7. Multi-turn agentic RL — observation token masking, sandboxed execution environments, anti-hacking audits
