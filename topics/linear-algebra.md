# Linear Algebra

## Overview

Linear algebra is the study of vector spaces, linear maps between them, and the structures that arise from these — matrices, eigenvalues, decompositions. It provides the language in which data, transformations, and computations in ML are expressed.

---

## The Mathematics

### Vectors and Vector Spaces

A **vector space** over a field $F$ (typically $\mathbb{R}$ or $\mathbb{C}$) is a set $V$ equipped with addition and scalar multiplication satisfying eight axioms (closure, associativity, commutativity, identity, inverses, distributivity). The primary intuition is that vectors are objects that can be scaled and added.

A **basis** is a minimal set of vectors that spans the entire space. In $\mathbb{R}^n$, any $n$ linearly independent vectors form a basis. The standard basis $\{e_1, \ldots, e_n\}$ has $e_i$ with a 1 in position $i$ and 0s elsewhere.

**Linear independence:** vectors $\{v_1, \ldots, v_k\}$ are linearly independent if $c_1 v_1 + \cdots + c_k v_k = 0$ implies all $c_i = 0$. No vector in the set is redundant — none can be expressed as a combination of the others.

### Matrices as Linear Maps

A matrix $A \in \mathbb{R}^{m \times n}$ defines a linear map $f: \mathbb{R}^n \to \mathbb{R}^m$ by $f(x) = Ax$. Every linear map between finite-dimensional vector spaces can be represented as a matrix (once bases are chosen).

Key matrix properties:
- **Rank:** dimension of the column space (image of the map); equals row rank
- **Nullspace (kernel):** set of all $x$ such that $Ax = 0$; dimension $= n - \text{rank}$ (rank-nullity theorem)
- **Invertibility:** a square matrix is invertible iff $\text{rank} = n$ iff $\det(A) \neq 0$

**Matrix multiplication** $AB$ represents function composition: first apply $B$, then $A$. This is *not* commutative in general ($AB \neq BA$).

### Systems of Linear Equations

$Ax = b$ is the central problem of linear algebra. Solutions exist iff $b$ is in the column space of $A$. When $A$ is square and invertible, the unique solution is $x = A^{-1}b$. In general:
- **Overdetermined** ($m > n$): more equations than unknowns → typically no exact solution → use least squares
- **Underdetermined** ($m < n$): fewer equations than unknowns → infinitely many solutions → use minimum-norm

The **pseudoinverse** $A^+$ (Moore-Penrose) gives the least-squares minimum-norm solution $x = A^+b$ in all cases.

### Inner Products and Norms

An **inner product** $\langle u, v \rangle$ on a real vector space satisfies symmetry, linearity in the first argument, and positive-definiteness ($\langle v, v \rangle > 0$ for $v \neq 0$). The standard dot product is $u \cdot v = u^\top v = \sum_i u_i v_i$.

The **norm** induced by an inner product is $\|v\| = \sqrt{\langle v, v \rangle}$. The Euclidean norm $\|v\|_2 = \sqrt{\sum v_i^2}$. Other norms: $\|v\|_1 = \sum |v_i|$, $\|v\|_\infty = \max |v_i|$.

**Cosine similarity:**

$$\cos \theta = \frac{u^\top v}{\|u\| \|v\|}$$

The angle $\theta$ between vectors measures their geometric relationship; orthogonality ($\theta = 90°$) means $u^\top v = 0$.

**Projection:** the projection of $v$ onto $u$ is $\text{proj}_u(v) = \frac{u^\top v}{u^\top u} u$. Orthogonal projection onto a subspace is the foundation of least squares.

### Eigenvalues and Eigenvectors

> 📺 **Visual intuition:** [3Blue1Brown — Eigenvectors and eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues)

For a square matrix $A \in \mathbb{R}^{n \times n}$, a nonzero vector $v$ is an **eigenvector** with **eigenvalue** $\lambda$ if:

$$Av = \lambda v$$

The eigenvalue equation $(A - \lambda I)v = 0$ has nonzero solutions iff $\det(A - \lambda I) = 0$, giving the **characteristic polynomial** of degree $n$. The $n$ roots (possibly complex, possibly repeated) are the eigenvalues.

Geometric interpretation: eigenvectors are the axes along which $A$ acts by pure scaling. The eigenvalue $\lambda$ is the scale factor.

For a **symmetric matrix** $A = A^\top$ (the most important case in ML):
- All eigenvalues are real
- Eigenvectors corresponding to distinct eigenvalues are orthogonal
- $A$ is always diagonalizable: $A = Q\Lambda Q^\top$ where $Q$ is orthogonal and $\Lambda$ is diagonal

A symmetric matrix is **positive definite** (PD) if all eigenvalues are positive, equivalently $x^\top A x > 0$ for all $x \neq 0$. Positive semi-definite (PSD): eigenvalues $\geq 0$.

### Matrix Decompositions

> 📺 **Visual intuition:** [3Blue1Brown — Linear transformations and matrices](https://www.3blue1brown.com/lessons/linear-transformations)

**Eigendecomposition (ED):** $A = PDP^{-1}$ where columns of $P$ are eigenvectors and $D$ is diagonal with eigenvalues. Exists when $A$ has $n$ linearly independent eigenvectors. For symmetric $A$: $A = Q\Lambda Q^\top$ (spectral theorem).

**Singular Value Decomposition (SVD):** For any matrix $A \in \mathbb{R}^{m \times n}$:

$$A = U \Sigma V^\top$$

where $U \in \mathbb{R}^{m \times m}$ and $V \in \mathbb{R}^{n \times n}$ are orthogonal, and $\Sigma \in \mathbb{R}^{m \times n}$ is diagonal with non-negative entries $\sigma_1 \geq \sigma_2 \geq \cdots \geq 0$ (singular values). The SVD always exists and is one of the most important results in applied mathematics.

The columns of $U$ (left singular vectors) and $V$ (right singular vectors) form orthonormal bases. The rank of $A$ equals the number of nonzero singular values.

**Truncated SVD:** keeping only the top $k$ singular values and vectors gives the best rank-$k$ approximation to $A$ in both the Frobenius and spectral norms (Eckart-Young theorem):

$$A_k = U_k \Sigma_k V_k^\top$$

**LU Decomposition:** $A = LU$, lower × upper triangular. Used for numerically stable Gaussian elimination. With pivoting: $PA = LU$.

**QR Decomposition:** $A = QR$, orthogonal × upper triangular. Used for numerically stable least squares and eigenvalue algorithms.

**Cholesky Decomposition:** for PSD matrix $A$: $A = LL^\top$ where $L$ is lower triangular. Twice as efficient as LU for symmetric problems.

### The Four Fundamental Subspaces

Every matrix $A \in \mathbb{R}^{m \times n}$ with rank $r$ has four associated subspaces:

```mermaid
graph LR
    subgraph Rn["Input space ℝⁿ"]
        RS["Row space C(Aᵀ)\ndim = r"]
        NS["Nullspace N(A)\ndim = n − r"]
    end
    subgraph Rm["Output space ℝᵐ"]
        CS["Column space C(A)\ndim = r"]
        LN["Left nullspace N(Aᵀ)\ndim = m − r"]
    end
    RS -->|"A maps to"| CS
    NS -->|"A maps to"| Zero["{ 0 }"]
    RS -.-|"⊥"| NS
    CS -.-|"⊥"| LN
```

The orthogonality relationships are exact: the row space and nullspace are orthogonal complements in $\mathbb{R}^n$; the column space and left nullspace are orthogonal complements in $\mathbb{R}^m$.

This structure explains when $Ax = b$ has solutions: $b$ must lie in $C(A)$, and the solution is unique iff $N(A) = \{0\}$ (i.e., rank $= n$).

### Orthogonality and Gram-Schmidt

Vectors $u, v$ are **orthogonal** if $u^\top v = 0$. A set of vectors is **orthonormal** if they are pairwise orthogonal and each has unit norm.

**Gram-Schmidt orthogonalization:** given linearly independent vectors $\{a_1, \ldots, a_n\}$, produces an orthonormal basis $\{q_1, \ldots, q_n\}$ spanning the same space:

$$u_k = a_k - \sum_{j=1}^{k-1} \frac{a_k^\top u_j}{u_j^\top u_j} u_j, \qquad q_k = \frac{u_k}{\|u_k\|}$$

Gram-Schmidt is the algorithm behind QR decomposition (the columns of $Q$ are exactly the Gram-Schmidt vectors).

**Orthogonal projection** onto a subspace with orthonormal basis $Q = [q_1 \cdots q_k]$:

$$P = QQ^\top$$

The projection of vector $b$ onto the subspace is $Pb = QQ^\top b$.

### Least Squares

When $Ax = b$ has no exact solution, the least-squares solution minimizes $\|Ax - b\|^2$. Setting the gradient to zero gives the **normal equations:**

$$A^\top A x = A^\top b \implies \hat{x} = (A^\top A)^{-1} A^\top b \quad \text{(when } A^\top A \text{ is invertible)}$$

The least-squares solution $\hat{x}$ satisfies $A\hat{x} = Pb$, where $P = A(A^\top A)^{-1}A^\top$ is the projection matrix onto $C(A)$. The residual $b - A\hat{x}$ lies in $N(A^\top)$ — it is orthogonal to every column of $A$.

This is the mathematical foundation of linear regression.

### Change of Basis

If $B = \{b_1, \ldots, b_n\}$ is a basis for $\mathbb{R}^n$, any vector $x$ can be uniquely written $x = c_1 b_1 + \cdots + c_n b_n$. The coordinate vector $[x]_B = (c_1, \ldots, c_n)^\top$ represents $x$ in basis $B$.

A linear map represented by matrix $A$ in the standard basis is represented by $B^{-1}AB$ in basis $B$. Diagonalization is exactly this: finding a basis in which the map is represented by a diagonal matrix.

---

## Relevance to AI and Machine Learning

### Data Representation

Every dataset is a matrix. A dataset of $m$ samples with $n$ features is $X \in \mathbb{R}^{m \times n}$. A single image (e.g. 28×28 pixels) is a vector in $\mathbb{R}^{784}$. A batch of 32 such images is a matrix in $\mathbb{R}^{32 \times 784}$. Understanding data as living in a vector space — and thinking about its dimensionality, span, and rank — is foundational.

### Neural Network Layers

A fully connected (dense) layer is a matrix multiplication followed by a nonlinearity:

$$\text{output} = f(Wx + b)$$

where $W \in \mathbb{R}^{m \times n}$ is the weight matrix, $x \in \mathbb{R}^n$ is the input, $b \in \mathbb{R}^m$ is the bias, and $f$ is applied elementwise. A deep network with $L$ layers computes:

$$h^1 = f(W^1 x + b^1), \quad h^2 = f(W^2 h^1 + b^2), \quad \ldots, \quad \hat{y} = W^L h^{L-1} + b^L$$

The entire forward pass is a sequence of matrix multiplications. This is why GPUs — optimized for massively parallel matrix operations — are essential to deep learning.

### Principal Component Analysis (PCA)

PCA finds the directions of maximum variance in data. Given centered data $X \in \mathbb{R}^{m \times n}$, form the covariance matrix $C = \frac{1}{m} X^\top X \in \mathbb{R}^{n \times n}$. PCA computes the eigendecomposition $C = Q\Lambda Q^\top$. The eigenvectors (principal components) form a new basis ranked by variance explained (eigenvalues).

Equivalently via SVD: $X = U\Sigma V^\top$, and the principal components are the columns of $V$. The projection of $X$ onto the top $k$ components is $XV_k \in \mathbb{R}^{m \times k}$ — a dimensionality reduction from $n$ to $k$ dimensions.

**Example:** In a face recognition dataset with images in $\mathbb{R}^{10000}$, PCA reveals that the first ~100 principal components capture most variance ("eigenfaces"). Projecting onto these 100 dimensions compresses each image 100× while retaining identity-relevant information.

### Attention Mechanisms and Transformers

The scaled dot-product attention in transformers is:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

where $Q, K, V \in \mathbb{R}^{n \times d}$ are matrices. $QK^\top \in \mathbb{R}^{n \times n}$ is a matrix of inner products — each entry measures similarity between a query and a key vector. The inner product $\langle q_i, k_j \rangle$ is large when the query and key vectors are aligned, which is exactly the notion of cosine similarity rescaled.

### Singular Value Decomposition in Practice

**Recommendation systems:** A user-item rating matrix $R \in \mathbb{R}^{u \times i}$ is typically huge and sparse. The truncated SVD $R \approx U_k \Sigma_k V_k^\top$ factors $R$ into $k$ latent factors — the user matrix $U_k$ and item matrix $V_k$ capture latent preferences and features respectively.

**Model compression (LoRA):** Weight matrices in large models can be approximated by low-rank factorizations $W \approx UV^\top$ with $U \in \mathbb{R}^{m \times k}$, $V \in \mathbb{R}^{n \times k}$ ($k \ll \min(m,n)$), reducing parameter count from $mn$ to $k(m+n)$. LoRA (Low-Rank Adaptation) for fine-tuning LLMs uses exactly this idea.

### Eigenvalues in Optimization

The **condition number** $\kappa(A) = \sigma_{\max} / \sigma_{\min}$ determines how difficult an optimization problem is. A high condition number means directions in parameter space have wildly different curvatures — gradient descent oscillates in steep directions and crawls in flat ones.

The Hessian $H = \nabla^2 L(\theta) \in \mathbb{R}^{n \times n}$ is a symmetric matrix whose eigenvalues give the curvature of $L$ in each eigenvector direction. Newton's method uses $H^{-1}$ to take steps that account for all curvatures simultaneously. Methods like Adam approximate this diagonal curvature information.

### Convolutions as Matrix Operations

A 1D convolution of signal $x \in \mathbb{R}^n$ with kernel $k \in \mathbb{R}^f$ is a linear operation expressible as multiplication by a Toeplitz matrix. Convolutional neural networks exploit this structure: weight sharing means the same kernel is applied across spatial positions, which is a structured linear map with far fewer parameters than a fully connected layer.

---

## Resources

### Primary Course

**MIT 18.06 — Linear Algebra** (Gilbert Strang)
The most widely used linear algebra course in the world.
- https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- Level: Undergraduate | Prerequisites: None

**MIT 18.065 — Matrix Methods in Data Analysis, Signal Processing, and Machine Learning**
Strang's follow-up course connecting linear algebra directly to ML.
- https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/
- Level: Advanced Undergraduate / Graduate

### Textbooks (Free)

**Mathematics for Machine Learning** — Deisenroth, Faisal, Ong
- Chapters 2–4: Linear algebra, analytic geometry, matrix decompositions
- PDF: https://mml-book.github.io/book/mml-book.pdf

### Video Series

**3Blue1Brown — Essence of Linear Algebra**
The best visual introduction. Builds geometric intuition for every major concept.
- https://www.3blue1brown.com/topics/linear-algebra

### Key Topics to Master (in order)

1. Vectors, vector spaces, linear independence, basis, span
2. Matrix multiplication as function composition
3. Solving $Ax = b$ — Gaussian elimination, RREF
4. The four fundamental subspaces and their orthogonality relationships
5. Orthogonality, projections, Gram-Schmidt
6. Least squares — normal equations, QR approach
7. Eigenvalues, eigenvectors, diagonalization
8. Symmetric matrices and the spectral theorem
9. Positive definite matrices
10. Singular Value Decomposition (SVD)
11. Applications: PCA, pseudoinverse, low-rank approximation
