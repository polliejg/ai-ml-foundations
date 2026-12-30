# Computer Vision

## Overview

Computer vision is the field of AI concerned with enabling machines to interpret and understand visual data — images, video, and 3D scenes. It is one of the most mature applied areas of deep learning, driven by the combination of large labeled datasets, GPU compute, and the convolutional neural network. Modern computer vision has expanded from classification to detection, segmentation, generation, and 3D understanding, with the transformer architecture increasingly replacing the CNN as the dominant backbone.

---

## The Mathematics

### Image Representation

A digital image is a tensor $X \in \mathbb{R}^{H \times W \times C}$ — a grid of $H \times W$ pixels with $C$ color channels ($C=1$ grayscale, $C=3$ RGB). Pixel values are integers in $[0, 255]$, typically normalized to $[0, 1]$ or $[-1, 1]$ during training.

**Spatial frequency:** images can be represented in the frequency domain via the 2D Discrete Fourier Transform:

$$F[u, v] = \sum_h \sum_w X[h, w]\, \exp\!\left(-2\pi i\!\left(\frac{uh}{H} + \frac{vw}{W}\right)\right)$$

Low frequencies (small $u, v$) capture global structure; high frequencies capture edges and fine texture. Convolutions become pointwise multiplications in the frequency domain (convolution theorem) — the mathematical basis for efficient convolution via FFT.

### 2D Convolution

For a single-channel input $X \in \mathbb{R}^{H \times W}$ and kernel $K \in \mathbb{R}^{F \times F}$ ($F$ typically odd: 3, 5, 7), the 2D convolution (technically cross-correlation as implemented in ML frameworks) is:

$$(X \star K)[h, w] = \sum_{j=0}^{F-1}\sum_{k=0}^{F-1} X[h+j,\, w+k] \cdot K[j, k]$$

Output spatial dimension: $H_{\text{out}} = \lfloor(H - F + 2P)/S\rfloor + 1$, where $P$ is padding and $S$ is stride. **Same padding** ($P = (F-1)/2$, $S = 1$ for odd $F$) preserves spatial dimensions.

**Multiple channels:** for input $X \in \mathbb{R}^{H \times W \times C}$ and $C'$ output channels, use $C'$ kernels each of size $F \times F \times C$:

$$Y[h, w, c'] = \sum_c \sum_j \sum_k K[c', c, j, k] \cdot X[h+j,\, w+k,\, c]$$

Total parameters per conv layer: $C' \times C \times F \times F$ — independent of spatial dimensions $H, W$. This **weight sharing** is the key efficiency gain: the same kernel applies at every spatial position, encoding translation equivariance (shifting the input shifts the output correspondingly).

### Data Augmentation

Training with transformations of the input that preserve the label — flips, crops, rotations, color jitter — is equivalent to training on a larger implicit dataset:

$$\mathbb{E}_{\text{aug}}\!\left[L(f(\text{aug}(x)),\, y)\right] \approx \mathbb{E}_{x' \sim p_{\text{aug}}}\!\left[L(f(x'),\, y)\right]$$

where $p_{\text{aug}}$ is the distribution over augmented views. Augmentation forces the model to learn representations invariant to the applied transformations.

**Mixup** goes further — train on convex combinations of pairs:

$$\tilde{x} = \lambda x_i + (1-\lambda)x_j, \qquad \tilde{y} = \lambda y_i + (1-\lambda)y_j, \qquad \lambda \sim \text{Beta}(\alpha, \alpha)$$

This regularizes the model to behave linearly between training points, reducing overconfidence on out-of-distribution inputs.

### Intersection over Union (IoU)

For object detection and segmentation, the standard overlap metric is:

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

For bounding boxes: $\text{IoU}$ is the area of overlap divided by the area of the union of predicted and ground-truth boxes. $\text{IoU} \geq 0.5$ is conventionally a true positive. **mAP** (mean Average Precision) averages the area under the precision-recall curve across IoU thresholds and classes.

---

## Key Architectures and Methods

### CNN Backbone Evolution

**AlexNet (2012):** 5 conv layers + 3 FC layers. First to use ReLU and GPU training at scale. Reduced ImageNet top-5 error from 26% to 15%.

**VGGNet (2014):** showed that stacked $3 \times 3$ convolutions achieve the same receptive field as larger kernels ($7 \times 7$, $5 \times 5$) with fewer parameters and more nonlinearities. $3 \times 3$ convolutions with $2 \times 2$ max pooling became the standard.

**ResNet (2015):** very deep networks (100+ layers) fail to train due to vanishing gradients, not lack of capacity. Skip connections solve this:

$$y = F(x, \{W_i\}) + x$$

The layer need only learn the **residual** $F(x) = y - x$ — correcting small errors rather than representing the full transformation. The skip connection provides a direct gradient pathway: $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\!\left(\frac{\partial F}{\partial x} + I\right)$. The identity term $I$ prevents gradient vanishing even at 100+ layers.

**EfficientNet (2019):** compound scaling — scale network width, depth, and input resolution simultaneously with fixed ratios determined by neural architecture search, achieving new Pareto-optimal accuracy-vs-compute tradeoffs.

### Object Detection

**Two-stage detectors (Faster R-CNN):**
1. **Region Proposal Network (RPN):** a small CNN that slides over feature maps and proposes candidate bounding boxes likely to contain objects, along with objectness scores
2. **RoI Pooling:** extract fixed-size features from each proposed region
3. **Classification + regression head:** classify each proposal and refine the box

Loss function — classification (cross-entropy) + bounding box regression (smooth $L_1$ loss on anchor offsets):

$$L = L_{\text{cls}} + \lambda\, L_{\text{reg}}$$

**Single-stage detectors (YOLO):** predict bounding boxes and class probabilities directly from the feature map in a single pass. YOLO divides the image into an $S \times S$ grid; each cell predicts $B$ bounding boxes with confidence scores:

$$\text{Confidence} = P(\text{object}) \times \text{IoU}(\text{pred},\, \text{ground truth})$$

Dramatically faster than two-stage methods; trades some accuracy for speed.

**Non-Maximum Suppression (NMS):** greedily select the highest-confidence prediction, remove all others with $\text{IoU} > \text{threshold}$, repeat. Reduces redundant overlapping detections.

### Semantic and Instance Segmentation

**Semantic segmentation:** classify every pixel into one of $C$ classes. **Fully Convolutional Networks (FCN):** replace the final FC layers of a classification CNN with $1 \times 1$ convolutions to produce a dense prediction map, then upsample with transposed convolutions or bilinear interpolation.

**U-Net:** encoder-decoder with skip connections between corresponding encoder and decoder levels at each resolution:

```mermaid
graph TD
    In["Input Image\nH×W×C"] --> E1["Encoder Block 1\nConv + Pool → H/2×W/2"]
    E1 --> E2["Encoder Block 2\nConv + Pool → H/4×W/4"]
    E2 --> E3["Encoder Block 3\nConv + Pool → H/8×W/8"]
    E3 --> BN["Bottleneck\nH/8×W/8 (deepest features)"]
    BN --> D3["Decoder Block 3\nUpsample + Conv → H/4×W/4"]
    D3 --> D2["Decoder Block 2\nUpsample + Conv → H/2×W/2"]
    D2 --> D1["Decoder Block 1\nUpsample + Conv → H×W"]
    D1 --> Out["Segmentation Map\nH×W×C"]

    E1 -. "skip connection\n(high-res features)" .-> D1
    E2 -. "skip connection" .-> D2
    E3 -. "skip connection" .-> D3
```

Encoder extracts increasingly abstract features (downsampling with pooling); decoder reconstructs spatial detail (upsampling). Skip connections pass high-frequency spatial detail directly from encoder to decoder — detail the decoder cannot recover from the compressed bottleneck alone.

**Instance segmentation (Mask R-CNN):** extends Faster R-CNN with a third parallel head that predicts a binary segmentation mask for each detected object instance, operating on the RoI-pooled features via a small FCN.

### Generative Models for Vision

**Generative Adversarial Networks (GANs):** a generator $G$ and discriminator $D$ trained in a minimax game:

$$\min_G\max_D\; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

```mermaid
graph LR
    Z["Noise z ~ p(z)"] --> G["Generator G\n(learns p_data)"]
    G --> Fake["Fake image G(z)"]
    Real["Real image x ~ p_data"] --> D["Discriminator D\n(learns to distinguish)"]
    Fake --> D
    D --> Loss["D: maximize log D(x) + log(1−D(G(z)))\nG: minimize log(1−D(G(z)))"]
```

At the Nash equilibrium, $D(x) = 1/2$ everywhere and $G(z) \sim p_{\text{data}}$. Training GANs is notoriously unstable — the discriminator can overpower the generator (vanishing gradients for $G$) or vice versa. **Wasserstein GAN** replaces the JS divergence with the Wasserstein-1 distance, which provides a smoother, more meaningful loss that doesn't saturate.

**Diffusion Models:** define a forward process that progressively adds Gaussian noise to data over $T$ timesteps:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1-\beta_t}\, x_{t-1},\; \beta_t I\right)$$

```mermaid
graph LR
    X0["x₀\n(clean image)"] -->|"add noise β₁"| X1["x₁"]
    X1 -->|"add noise β₂"| X2["x₂"]
    X2 -->|"..."| XT["xₜ\n(pure noise ~𝒩(0,I))"]
    XT -->|"denoise\nε_θ(xₜ,t)"| XT1["xₜ₋₁"]
    XT1 -->|"denoise"| XT2["..."]
    XT2 -->|"denoise"| X0r["x̂₀\n(generated image)"]
```

Using the reparameterization $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$, where $\bar{\alpha}_t = \prod_{s \leq t}(1 - \beta_s)$, one can sample $x_t$ directly from $x_0$ in closed form.

A neural network $\varepsilon_\theta(x_t, t)$ is trained to predict the added noise:

$$L = \mathbb{E}_{x_0,\,\varepsilon,\,t}\!\left[\|\varepsilon - \varepsilon_\theta(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon,\; t)\|^2\right]$$

The reverse (denoising) process is:

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\!\left(x_{t-1};\; \mu_\theta(x_t, t),\; \sigma_t^2 I\right)$$

$$\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t, t)\right)$$

Diffusion models underpin Stable Diffusion, DALL-E 3, and Imagen. They achieve higher quality and better mode coverage than GANs, at the cost of many denoising steps at inference. Modern frontier image and video generators (Stable Diffusion 3, Flux, Sora-class models) generalize this via **Flow Matching / Rectified Flows** and **Diffusion Transformers (DiT)** — see [Generative & Multimodal Models](generative-and-multimodal.md).

### Vision Transformers (ViT)

ViT applies the standard transformer architecture directly to images by splitting an image into non-overlapping patches of size $P \times P$ and treating each patch as a token:

$$x_i = \text{flatten}(\text{patch}_i) \cdot E + \text{pos}_i, \qquad E \in \mathbb{R}^{(P^2 \cdot C) \times d}$$

where $E$ is a learned linear projection from flattened patch pixels to the $d$-dimensional model dimension. The transformer processes this sequence of $n = (H/P)(W/P)$ patch tokens with standard multi-head self-attention.

ViT requires much larger datasets than CNNs to match their performance — the CNN's inductive bias of translation equivariance is beneficial on small datasets. Pre-trained on large datasets (ImageNet-21k, JFT), ViT matches or exceeds CNNs. **DINOv2**, **SigLIP**, and **SAM** (Segment Anything Model) are prominent ViT-based systems.

---

## Resources

### Primary Courses

**Stanford CS231N — Convolutional Neural Networks for Visual Recognition**
The gold-standard academic course for computer vision. All lecture notes, slides, and assignments are free.
- http://cs231n.stanford.edu/
- Level: Graduate | Prerequisites: Linear algebra, Python, basic ML

### Video / Practical

**fast.ai — Practical Deep Learning (Computer Vision sections)**
Chapters 1–8 cover image classification, transfer learning, multi-label classification, segmentation.
- https://course.fast.ai/
- Level: Practitioner | All notebooks free

### Textbooks (Free)

**Dive Into Deep Learning (D2L)** — Chapters on CNNs, modern architectures, object detection, semantic segmentation, GANs.
- https://d2l.ai/ (Chapters 7–14)

**Computer Vision: Algorithms and Applications (2nd ed.)** — Szeliski
A comprehensive reference covering classical CV through deep learning. Free draft available.
- https://szeliski.org/Book/

### Key Topics to Master (in order)

1. Image representation — tensors, channels, normalization, spatial frequency
2. 2D convolution — mathematical definition, padding, stride, output dimensions
3. Weight sharing and translation equivariance — why CNNs have so few parameters
4. Pooling layers — max pooling, average pooling, spatial reduction
5. Receptive fields — how depth increases the effective context of each output neuron
6. ResNets and skip connections — residual learning, gradient highway, why depth became tractable
7. Transfer learning — fine-tuning pre-trained models on small datasets
8. Data augmentation — flips, crops, color jitter, mixup — the statistical argument
9. Object detection — anchor boxes, RPN, IoU, NMS, YOLO vs. Faster R-CNN
10. Semantic segmentation — FCN, U-Net encoder-decoder with skip connections
11. GANs — minimax objective, training dynamics, Wasserstein distance
12. Diffusion models — forward noising process, $\varepsilon$-prediction objective, denoising reverse process
13. Vision Transformers (ViT) — patch tokenization, when ViTs outperform CNNs
