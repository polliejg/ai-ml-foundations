# Natural Language Processing (NLP)

## Overview

Natural Language Processing is the subfield of AI concerned with enabling machines to process, understand, and generate human language. Modern NLP is dominated by large language models (LLMs) built on the transformer architecture. Understanding why these models work — and when they fail — requires grounding in the mathematics of text representation, sequence modeling, probability, and information theory.

---

## The Mathematics

### Language Models

A **language model** defines a probability distribution over sequences of tokens. Given vocabulary $\mathcal{V}$ and sequence $(x_1, x_2, \ldots, x_n)$, a language model estimates:

$$p(x_1, x_2, \ldots, x_n) = \prod_{t=1}^n p(x_t \mid x_1, \ldots, x_{t-1})$$

by the chain rule of probability. The core task is estimating $p(x_t \mid x_1, \ldots, x_{t-1})$ — the next-token distribution given all preceding context.

**N-gram models:** approximate by a Markov assumption:

$$p(x_t \mid x_1, \ldots, x_{t-1}) \approx p(x_t \mid x_{t-n+1}, \ldots, x_{t-1})$$

**Neural language models:** replace count-based estimation with a neural network outputting a distribution over $\mathcal{V}$:

$$p(x_t \mid x_{<t};\, \theta) = \text{softmax}(f_\theta(x_1, \ldots, x_{t-1}))$$

Training: minimize cross-entropy (negative log-likelihood) over the corpus:

$$L(\theta) = -\frac{1}{T}\sum_{t=1}^T \log p(x_t \mid x_{<t};\, \theta)$$

**Perplexity:**

$$\text{PP} = \exp(L) = \exp\!\left(-\frac{1}{T}\sum_t \log p(x_t \mid x_{<t})\right)$$

A model with perplexity $k$ is as uncertain per token as a uniform distribution over $k$ tokens.

### Text Representations

**One-hot encoding:** each token in vocabulary $|\mathcal{V}|$ is a basis vector in $\mathbb{R}^{|\mathcal{V}|}$. Sparse, high-dimensional, no semantic information.

**TF-IDF:** for term $t$ in document $d$ and corpus $\mathcal{D}$:

$$\text{TF-IDF}(t, d) = \underbrace{\frac{\text{count}(t, d)}{|d|}}_{\text{TF}} \cdot \underbrace{\log\frac{|\mathcal{D}|}{|\{d' : t \in d'\}|}}_{\text{IDF}}$$

TF weights terms frequent in the document; IDF down-weights terms common across all documents.

### Word Embeddings

**Distributional hypothesis:** words appearing in similar contexts have similar meanings (Harris, 1954). This motivates dense word embeddings learned from co-occurrence statistics.

**Word2Vec skip-gram objective:** given center word $w_t$ and context window of size $k$, maximize:

$$L = \sum_t \sum_{-k \leq j \leq k,\, j \neq 0} \log p(w_{t+j} \mid w_t), \qquad p(w_o \mid w_i) = \frac{e^{v_o^\top v_i}}{\sum_w e^{v_w^\top v_i}}$$

The denominator sum over the full vocabulary is intractable → **negative sampling:**

$$\log \sigma(v_o^\top v_i) + \sum_{k=1}^K \mathbb{E}_{w_n \sim P_n}\!\left[\log \sigma(-v_{w_n}^\top v_i)\right]$$

where $P_n(w) \propto \text{count}(w)^{3/4}$. The resulting embeddings capture semantic structure: $\text{king} - \text{man} + \text{woman} \approx \text{queen}$.

**GloVe:** factorize the log co-occurrence matrix $X$ where $X_{ij} = \text{count of word } j \text{ in context of } i$:

$$L = \sum_{i,j} f(X_{ij})\left(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2$$

Weighted matrix factorization of the log co-occurrence matrix — directly connected to SVD-based approaches.

### Tokenization

Modern LLMs use **subword tokens** rather than words or characters.

**Byte-Pair Encoding (BPE):**
1. Initialize vocabulary with all characters
2. Count all adjacent pairs in the corpus
3. Merge the most frequent pair into a new token
4. Repeat until vocabulary reaches target size

BPE produces a vocabulary where common words are single tokens and rare words are split into meaningful subword pieces. Modern frontier LLMs use **byte-level BPE** (no out-of-vocabulary `<UNK>` tokens) with vocabulary sizes of 100K–256K (e.g., Llama 3 uses 128K, Gemma uses 256K). Larger vocabularies improve compression (fewer tokens per document, reducing inference latency and extending effective context) at the cost of larger embedding/unembedding matrices and slower softmax computation. Regex pre-tokenization (e.g., splitting digits individually or into 3-digit groups) significantly affects arithmetic and code performance.

### Self-Attention (Mathematical Details)

For a sequence of token embeddings $X \in \mathbb{R}^{n \times d}$:

**Step 1 — Project to Q, K, V:**

$$Q = X W^Q, \quad K = X W^K, \quad V = X W^V \qquad (W^Q, W^K, W^V \in \mathbb{R}^{d \times d_k})$$

**Step 2 — Compute attention weights:**

$$A = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times n}$$

$A_{ij}$ is the attention weight from token $i$ to token $j$. Softmax is applied row-wise.

**Step 3 — Compute output:**

$$\text{Output} = A V \in \mathbb{R}^{n \times d_v}$$

**Causal masking (autoregressive models):** set $A_{ij} = -\infty$ for $j > i$ before softmax — implements the autoregressive factorization $p(x_t \mid x_{<t})$ within the attention computation.

**Computational complexity:** $QK^\top$ costs $O(n^2 d_k)$; attention matrix $A \in \mathbb{R}^{n \times n}$ requires $O(n^2)$ memory. For long sequences this is the primary bottleneck. FlashAttention computes exact attention in $O(n)$ memory via tiling.

---

## Key Models and Techniques

### Encoder vs. Decoder Architectures

```mermaid
graph LR
    subgraph Encoder["BERT-style Encoder"]
        direction TB
        ET["All tokens attend\nto all others\n(bidirectional)"]
        EM["Pre-trained with\nMasked LM (MLM)"]
        EU["Best for: classification\nNER, extractive QA"]
    end
    subgraph Decoder["GPT-style Decoder"]
        direction TB
        DT["Each token attends\nonly to past tokens\n(causal masking)"]
        DM["Pre-trained with\nnext-token prediction"]
        DU["Best for: generation\ndialogue, reasoning"]
    end
    subgraph EncDec["T5-style Encoder-Decoder"]
        direction TB
        ED["Encoder: bidirectional\nDecoder: causal\n+ cross-attention"]
        EDU["Best for: translation\nsummarization"]
    end
```

**BERT (encoder)** pre-trains with Masked Language Modeling (MLM): randomly mask 15% of tokens, predict them from context. Produces rich contextual embeddings.

**GPT (decoder)** pre-trains with causal language modeling: predict the next token from all preceding tokens. The architecture underlying GPT-4, Claude, Llama, Mistral.

### Pre-Training and Fine-Tuning

**Transfer learning in NLP:** pre-train a large model on a massive corpus (self-supervised, no labels required), then fine-tune on a small labeled dataset. The pre-trained model captures general language structure; fine-tuning adapts it to the target task.

**LoRA (Low-Rank Adaptation):** the dominant PEFT (parameter-efficient fine-tuning) method. For each weight matrix $W_0 \in \mathbb{R}^{m \times n}$, add a low-rank perturbation:

$$W = W_0 + BA, \qquad B \in \mathbb{R}^{m \times r},\; A \in \mathbb{R}^{r \times n},\; r \ll \min(m, n)$$

Only $A$ and $B$ are trained (typically $r = 4$–$64$). At inference, $W_0 + BA$ is merged — zero added latency. The intuition: task-specific weight updates are low-dimensional. (See also [linear-algebra.md](linear-algebra.md) — SVD connection.)

### In-Context Learning and Chain-of-Thought

**In-context learning (ICL):** LLMs can perform a task given only a natural language description and a few examples in the prompt — without any parameter update. The model performs implicit Bayesian inference: given the examples as evidence, it updates its implicit prior over the task distribution.

For a prompt containing $k$ examples $\{(x_i, y_i)\}_{i=1}^k$ followed by query $x^*$, the model computes $p(y^* \mid x_1, y_1, \ldots, x_k, y_k, x^*)$. This emerges from the next-token prediction objective at sufficient scale.

**Chain-of-Thought (CoT):** including explicit reasoning steps in the prompt dramatically improves multi-step reasoning. Forcing the model to generate intermediate steps before the answer increases the probability of correct reasoning — because reasoning-trace tokens condition the final answer generation.

### Retrieval-Augmented Generation (RAG)

```mermaid
graph LR
    Q["Query q"] --> Enc["Dense Encoder\nf(q)"]
    Enc --> Ret["Retrieve top-k docs\nby similarity score(q,d) = f(q)ᵀg(d)"]
    Ret --> Ctx["Context: [d₁,...,dₖ, q]"]
    Ctx --> LLM["LLM generates\np(y | q, D)"]
```

Rather than relying solely on parametric memory (model weights), RAG retrieves relevant documents at inference time and conditions the LLM on them. Decouples parametric knowledge from non-parametric knowledge, enabling knowledge updates without retraining.

---

## Resources

### Primary Courses

**Stanford CS336 — Language Modeling from Scratch**
An open graduate course covering tokenizers, modern Transformers, Triton kernels, distributed training, scaling laws, pretraining data pipelines, and RL post-training from scratch.
- https://stanford-cs336.github.io/
- Level: Graduate | Full lectures, notes, and assignments free

**Stanford CS224N — NLP with Deep Learning**
The definitive academic course on modern NLP. Full lecture videos, slides, and assignments free.
- https://web.stanford.edu/class/cs224n/
- Level: Graduate | Prerequisites: Linear algebra, probability, ML

**Hugging Face NLP Course**
Practical transformer-based NLP: using pre-trained models, fine-tuning, datasets.
- https://huggingface.co/learn/nlp-course/
- Level: Practitioner | Free, with interactive notebooks

### Textbooks (Free)

**Speech and Language Processing (3rd ed. draft)** — Jurafsky & Martin
Comprehensive coverage of classical and modern NLP.
- Free draft: https://web.stanford.edu/~jurafsky/slp3/

**Dive Into Deep Learning** — Chapters 9–11: RNNs, attention, transformers
- https://d2l.ai/

### Visual Resources

**The Illustrated Transformer** — Jay Alammar
Outstanding visual walkthrough of the transformer architecture.
- https://jalammar.github.io/illustrated-transformer/

**The Illustrated BERT** — Jay Alammar
- https://jalammar.github.io/illustrated-bert/

### Key Topics to Master (in order)

1. Language modeling — chain rule factorization, next-token prediction objective
2. Perplexity — exponentiated cross-entropy, what it measures
3. N-gram models — Markov assumption, limitations
4. Distributional semantics — why context predicts meaning
5. Word2Vec — skip-gram objective, negative sampling, embedding geometry
6. GloVe — log co-occurrence matrix factorization
7. Tokenization — BPE algorithm, vocabulary size tradeoffs
8. Self-attention — Q, K, V projections, attention weight matrix, causal masking
9. Transformer architecture — multi-head attention, positional encoding, FFN layers
10. BERT vs GPT — encoder vs decoder, MLM vs causal LM pre-training objectives
11. Fine-tuning — full fine-tuning, LoRA low-rank adaptation
12. In-context learning — few-shot prompting, chain-of-thought reasoning
13. RAG — dense retrieval, conditioning on retrieved documents
14. Next steps for frontier LLMs — see [Scaling & Training Dynamics](scaling-and-training-dynamics.md), [Post-Training, RLVR & Agents](post-training-and-rlvr.md), and [Distributed Training & Inference](distributed-training-and-inference.md)
