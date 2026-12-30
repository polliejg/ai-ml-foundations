# Reinforcement Learning (RL)

## Overview

Reinforcement learning is the mathematical framework for sequential decision-making under uncertainty. An agent interacts with an environment, takes actions, observes outcomes, and receives rewards — learning a policy that maximizes cumulative reward. Unlike supervised learning (where labels are given), RL requires the agent to discover which actions are good through trial and error. It is the framework underlying AlphaGo, game-playing agents, robotic control, and the RLHF fine-tuning that produces aligned language models.

---

## The Mathematics

### Markov Decision Processes (MDPs)

A **Markov Decision Process** is a 5-tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:
- $\mathcal{S}$: state space
- $\mathcal{A}$: action space
- $P: \mathcal{S} \times \mathcal{A} \times \mathcal{S} \to [0,1]$: transition probability $P(s' \mid s, a)$
- $R: \mathcal{S} \times \mathcal{A} \to \mathbb{R}$: reward function $R(s, a)$
- $\gamma \in [0,1)$: discount factor

```mermaid
graph LR
    Agent -->|"action aₜ"| Environment
    Environment -->|"state sₜ₊₁"| Agent
    Environment -->|"reward rₜ"| Agent
```

The **Markov property:** $P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \ldots) = P(s_{t+1} \mid s_t, a_t)$. The future depends only on the present state and action.

A **policy** $\pi: \mathcal{S} \to \Delta(\mathcal{A})$ maps states to distributions over actions. The **return** is the discounted sum of future rewards:

$$G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$$

The discount factor $\gamma$ ensures $G_t$ is finite for bounded rewards ($|G_t| \leq R_{\max}/(1-\gamma)$) and reflects preference for sooner rewards.

### Value Functions

The **state-value function** of policy $\pi$:

$$V^\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$$

The **action-value function (Q-function):**

$$Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]$$

Relationship: $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$.

**Optimal value functions:** $V^*(s) = \max_\pi V^\pi(s)$, $Q^*(s,a) = \max_\pi Q^\pi(s,a)$.

Once $Q^*$ is known, the optimal policy is $\pi^*(s) = \arg\max_a Q^*(s, a)$.

### The Bellman Equations

The Bellman equations express value functions recursively:

```mermaid
graph TD
    S["State s"] --> A1["Action a₁\n(prob π(a₁|s))"]
    S --> A2["Action a₂\n(prob π(a₂|s))"]
    A1 --> S1["s' with prob P(s'|s,a₁)\nreward r"]
    A2 --> S2["s' with prob P(s'|s,a₂)\nreward r"]
    S1 --> V["γV(s')\n(future value)"]
    S2 --> V
```

**Bellman expectation equation:**

$$V^\pi(s) = \sum_a \pi(a \mid s)\left[R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')\right]$$

**Bellman optimality equation:**

$$V^*(s) = \max_a\left[R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s')\right]$$

$$Q^*(s,a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\max_{a'} Q^*(s', a')$$

The Bellman operator $T$ is a contraction mapping with factor $\gamma$ (under the $\infty$-norm), so iterating $T$ (**value iteration**) converges to $V^*$.

**Policy iteration:** alternates between (1) policy evaluation (solve $V^\pi$ exactly) and (2) policy improvement ($\pi'(s) = \arg\max_a Q^\pi(s,a)$). Guaranteed to converge to $\pi^*$ in finite steps for finite MDPs.

### The Policy Gradient Theorem

For parameterized stochastic policies $\pi_\theta(a \mid s)$, the gradient of the expected return is:

$$\nabla_\theta J(\theta) = \mathbb{E}_\pi\!\left[\nabla_\theta \log \pi_\theta(a \mid s) \cdot Q^\pi(s, a)\right]$$

**Derivation** (key step — the log derivative trick):

$$\nabla_\theta J(\theta) = \sum_s d^\pi(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\, Q^\pi(s,a)$$

$$= \sum_s d^\pi(s) \sum_a \pi_\theta(a \mid s) \underbrace{\frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)}}_{\nabla_\theta \log \pi_\theta(a \mid s)} Q^\pi(s,a) = \mathbb{E}_\pi\!\left[\nabla_\theta \log \pi_\theta(a \mid s) \cdot Q^\pi(s,a)\right]$$

Even though $R$ is unknown or non-differentiable, the gradient of $J$ w.r.t. $\theta$ is estimable from experience.

**Variance reduction with baselines:** the estimator $\nabla_\theta \log \pi_\theta(a \mid s) \cdot (Q^\pi(s,a) - b(s))$ has the same expectation for any baseline $b(s)$ (since $\mathbb{E}[\nabla \log \pi \cdot b(s)] = 0$). Using $b(s) = V^\pi(s)$ gives the **advantage function:**

$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$$

The advantage measures how much better action $a$ is than the average in state $s$.

### Temporal Difference Learning

**TD(0):** update after each step using the Bellman equation as a target:

$$V(s) \leftarrow V(s) + \alpha\underbrace{\left[r + \gamma V(s') - V(s)\right]}_{\text{TD error } \delta}$$

Combines the sampling efficiency of Monte Carlo methods with the bootstrapping of dynamic programming. Converges to $V^\pi$ for on-policy prediction.

**Q-Learning (off-policy):**

$$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$

Uses the $\max$ over next actions — learns $Q^*$ directly regardless of the policy used to generate data. Convergence guaranteed for tabular $Q$ with decaying learning rates and sufficient exploration.

---

## Key Algorithms

### Deep Q-Networks (DQN)

Replace the Q-table with a neural network $Q_\theta(s, a)$:

$$L(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}}\!\left[\left(r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a)\right)^2\right]$$

Two critical innovations (Mnih et al., 2015):

1. **Experience Replay:** store transitions $(s,a,r,s')$ in buffer $\mathcal{D}$; sample mini-batches uniformly. Breaks temporal correlations; improves data efficiency.

2. **Target Network:** use separate $Q_{\theta^-}$ (updated slowly: $\theta^- \leftarrow \theta$ every $N$ steps) for TD targets. Prevents chasing a moving target, stabilizing training.

### REINFORCE

The Monte Carlo policy gradient estimator:

$$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_n \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot G_t$$

Simple to implement but high variance — returns can be large and noisy, making learning slow. Adding a baseline (e.g., $V^\pi$ estimated by a critic) dramatically reduces variance.

### Proximal Policy Optimization (PPO)

Large policy gradient updates can destabilize training — a big step may move $\pi_\theta$ far from $\pi_{\text{old}}$ into a region where the gradient is unreliable. PPO (Schulman et al., 2017) constrains the update with a clipped objective:

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta)\, A_t,\; \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)\, A_t\right)\right]$$

where $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$ is the probability ratio. Clipping at $[1-\varepsilon, 1+\varepsilon]$ prevents rewarding overly large policy changes. PPO is the dominant on-policy RL algorithm and the backbone of RLHF.

### RLHF — Reinforcement Learning from Human Feedback

The technique underlying the alignment fine-tuning of modern LLMs:

```mermaid
graph TD
    A["1. Supervised Fine-Tuning (SFT)\nFine-tune base LLM on high-quality demonstrations"] 
    B["2. Reward Model Training\nCollect human preference pairs (yₐ ≻ y_b)\nTrain R_φ(x, y) via Bradley-Terry model"]
    C["3. RL Fine-Tuning (PPO)\nOptimize π_θ to maximize R_φ\nwith KL penalty vs. SFT model"]
    
    A --> B
    B --> C
```

**Phase 2 — Reward model:** train $R_\phi(x, y)$ to predict human preferences via the Bradley-Terry model:

$$P(y_a \succ y_b \mid x) = \sigma(R_\phi(x, y_a) - R_\phi(x, y_b))$$

Loss: $-\mathbb{E}[\log \sigma(R_\phi(x, y_w) - R_\phi(x, y_l))]$ where $y_w$ is the preferred response.

**Phase 3 — RL fine-tuning objective:**

$$\max_\theta\, \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta}\!\left[R_\phi(x, y)\right] - \beta \cdot \text{KL}(\pi_\theta(\cdot \mid x) \| \pi_{\text{SFT}}(\cdot \mid x))$$

The KL penalty prevents the policy from exploiting the reward model (reward hacking). $\beta$ controls the tradeoff between reward maximization and staying close to the pretrained model. Optimized with PPO.

> **Modern Frontier Post-Training:** Frontier reasoning and agentic models have moved beyond classical PPO-based RLHF to **DPO**, **critic-free RLVR (GRPO, RLOO, DAPO)** against programmatic verifiers, and **multi-turn agentic RL** in executable environments. See [Post-Training, RLVR & Agents](post-training-and-rlvr.md) for the full frontier treatment.

---

## Resources

### Primary Courses

**David Silver's UCL Course on Reinforcement Learning**
The definitive lecture series by one of the lead researchers behind AlphaGo.
- Lectures: https://www.youtube.com/playlist?list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ
- Slides: https://www.davidsilver.uk/teaching/
- Level: Graduate | All free

**Berkeley CS285 — Deep Reinforcement Learning**
- http://rail.eecs.berkeley.edu/deeprlcourse/
- Level: Graduate | Lecture videos and slides free

### Textbooks (Free)

**Reinforcement Learning: An Introduction (2nd ed.)** — Sutton & Barto
The definitive RL textbook.
- Free PDF: http://incompleteideas.net/book/the-book-2nd.html

**Spinning Up in Deep RL** — OpenAI
From theory to implementation of key algorithms (VPG, TRPO, PPO, DDPG, SAC).
- https://spinningup.openai.com/en/latest/

### Key Topics to Master (in order)

1. MDPs — the formal 5-tuple, transition probabilities, return, discount factor
2. Value functions — $V^\pi$ and $Q^\pi$, their relationship, optimal versions
3. Bellman equations — expectation and optimality equations, contraction mapping
4. Value and policy iteration — convergence guarantees for finite MDPs
5. Temporal difference learning — TD(0), TD error, bootstrapping vs. Monte Carlo
6. Q-learning — off-policy, convergence theorem, DQN
7. Experience replay and target networks — why both are necessary for DQN stability
8. The policy gradient theorem — derivation via the log derivative trick
9. Advantage functions — definition, variance reduction
10. Actor-critic — TD critic with policy gradient actor
11. PPO — probability ratio, clipping, why it constrains policy updates
12. RLHF — SFT → reward model (Bradley-Terry) → PPO fine-tuning pipeline
13. Exploration — $\varepsilon$-greedy, entropy regularization, curiosity-driven exploration
