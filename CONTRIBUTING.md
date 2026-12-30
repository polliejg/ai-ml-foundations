# Contributing

This guide aims to be the best open-source mathematics resource for AI/ML. Contributions are welcome, but quality is the priority — this is not a link collection. Every addition should meet the standard set by the existing content.

---

## What Makes a Good Contribution

**Resources:**
- Must be freely and legally available online (no piracy, no paywalls)
- Must be a primary source or genuinely the best available resource for a topic
- Must be accompanied by a brief explanation of *why* it belongs here — what does it add that existing resources don't?

**Content (topic pages, glossary):**
- Mathematical definitions must be precise — use formal notation
- ML applications must be specific — name the model, the equation, the paper
- Do not add content that is already covered elsewhere in the guide without a clear reason

---

## Types of Contributions Welcome

1. **New resources:** additional MIT OCW courses, open-access textbooks, or high-quality free video series that are genuinely better than what's listed for a topic
2. **Corrections:** mathematical errors, broken links, imprecise definitions
3. **New topic pages:** topics not yet covered (e.g., numerical methods, discrete mathematics, graph theory for GNNs)
4. **Glossary additions:** key terms not yet defined
5. **New learning paths:** e.g., a path focused on Bayesian ML, or reinforcement learning mathematics

---

## What We Will Not Accept

- Paid courses or paywalled resources (no Coursera, Udemy, Brilliant subscriptions, etc.)
- Promotional content or self-promotion
- "Awesome list" style link dumps without explanation
- Simplified or dumbed-down resources that sacrifice accuracy for accessibility
- Resources that duplicate existing entries without being meaningfully better

---

## Process

1. Open an issue describing the proposed addition or correction before submitting a pull request
2. For content additions, include a draft in the issue for discussion
3. Pull requests should be focused — one addition or fix per PR
4. All mathematical notation should use the LaTeX conventions established across the topic pages (`$...$` inline, `$$...$$` for display equations)

---

## Notation Conventions

This guide uses standard GitHub-Flavored Markdown LaTeX math:
- **Display equations:** `$$A = U \Sigma V^\top$$`
- **Inline math:** `$\nabla f(x)$`, `$A \in \mathbb{R}^{m \times n}$`, `$X \sim \mathcal{N}(\mu, \sigma^2)$`
- **Argmin/argmax:** `$\arg\min_\theta f(\theta)$`
- **Mermaid diagrams:** avoid raw `$...$` LaTeX inside Mermaid node/edge labels (use plain Unicode like `aₜ`, `W_g`, `θ` so diagrams render reliably on GitHub)
- **Glossary & concise lists:** inline Unicode (`ℝⁿˣᵐ`, `∇f`, `θ*`) is acceptable where it keeps prose lightweight, provided notation stays unambiguous.

---

## Reporting Issues

For broken links, mathematical errors, or unclear explanations, open an issue with:
- The file and section where the issue appears
- The specific problem
- (For errors) the correct version

---

Thank you for helping maintain the quality of this resource.
