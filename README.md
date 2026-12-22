# Neural Cellular Automata

A differentiable cellular automata system capable of learning local
transition rules to generate complex global structures from a single
initial cell.

This project explores emergent behavior, morphological growth,
structural stability, and self-regeneration through neural networks
and differentiable cellular simulations.

> Status: Under active development.

## Architecture

<p align="center">
  <img src="assets/pipeline.jpeg" alt="Neural Cellular Automata Pipeline" width="850">
</p>

Neural Cellular Automata (NCA) extend classical cellular automata
by replacing predefined transition rules with a learnable neural
network.

Each cell maintains a multidimensional state vector and updates
its internal state based exclusively on information extracted from
its local neighborhood.

Through repeated application of the same neural update rule,
complex global structures can emerge without centralized control.

## 1. Cellular State Representation

The cellular environment is represented as a three-dimensional tensor:

$$
S^{(t)} \in \mathbb{R}^{C \times H \times W}
$$

where:

- $C$ is the number of state channels.
- $H$ is the grid height.
- $W$ is the grid width.
- $t$ is the current simulation step.

Each individual cell contains a 16-dimensional state vector:

$$
s_{i,j}^{(t)} =
\begin{bmatrix}
r & g & b & \alpha & h_1 & \cdots & h_{12}
\end{bmatrix}^{T}
$$

| Channels | Description |
|----------|-------------|
| 0–2 | RGB color representation |
| 3 | Alpha channel and cellular viability |
| 4–15 | Learnable internal state representation |

The hidden channels provide internal memory and enable information
propagation between neighboring cells.

### Seed Initialization

The system begins with a single active cell located at the center
of the cellular grid.

$$
s_{i,j}^{(0)} =
\begin{cases}
[0,0,0,1,\ldots,1]^T,
& (i,j)=(i_c,j_c) \\
\mathbf{0}_{16},
& \text{otherwise}
\end{cases}
$$

All remaining cells are initialized to zero.

The baseline implementation uses a grid of size $48 \times 48$
with 16 state channels.

## 2. Local Perception

Each cell extracts information from its surrounding $3 \times 3$
neighborhood using three fixed convolution kernels.

### Identity Kernel

Preserves the current cellular state.

$$
K_I =
\begin{bmatrix}
0 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 0
\end{bmatrix}
$$

### Sobel X Kernel

Extracts horizontal spatial gradients.

$$
K_x =
\frac{1}{8}
\begin{bmatrix}
-1 & 0 & 1 \\
-2 & 0 & 2 \\
-1 & 0 & 1
\end{bmatrix}
$$

### Sobel Y Kernel

Extracts vertical spatial gradients.

$$
K_y =
\frac{1}{8}
\begin{bmatrix}
-1 & -2 & -1 \\
0 & 0 & 0 \\
1 & 2 & 1
\end{bmatrix}
$$

Each kernel is independently applied to every state channel
using depthwise convolution.

The perception operation is defined as:

$$
P_{c,k,i,j}^{(t)} =
\sum_{u=-1}^{1}
\sum_{v=-1}^{1}
K_k[u+1,v+1]S_{c,i+u,j+v}^{(t)}
$$

where $k \in \{I,x,y\}$ identifies the perception kernel.
Zero padding is applied at the grid boundaries.

The resulting perception tensor is:

$$
P^{(t)} =
\mathcal{Z}(S^{(t)})
\in \mathbb{R}^{3C \times H \times W}
$$

For $C=16$, each cell receives a 48-dimensional perception vector:

$$
p_{i,j}^{(t)} \in \mathbb{R}^{48}
$$

The perception kernels are fixed and contain no trainable parameters.

## 3. Neural Update Rule

The perception vector is processed by a lightweight neural network
consisting of two pointwise convolutional layers.

| Layer | Input | Output | Activation |
|-------|------:|-------:|------------|
| Perception | 16 | 48 | Fixed kernels |
| Pointwise convolution | 48 | 128 | ReLU |
| Pointwise convolution | 128 | 16 | Linear |

The first layer transforms the perception vector into a
128-dimensional hidden representation:

$$
a_{i,j}^{(t)} =
\operatorname{ReLU}
\left(W_1p_{i,j}^{(t)}+b_1\right)
$$

The second layer predicts a residual cellular state update:

$$
\Delta s_{i,j}^{(t)} =
W_2a_{i,j}^{(t)}+b_2
$$

The complete neural update function is:

$$
\mathcal{A}_{\theta}(p) =
W_2\operatorname{ReLU}(W_1p+b_1)+b_2
$$

where:

$$
W_1 \in \mathbb{R}^{128 \times 48}
$$

$$
b_1 \in \mathbb{R}^{128}
$$

$$
W_2 \in \mathbb{R}^{16 \times 128}
$$

$$
b_2 \in \mathbb{R}^{16}
$$

### Trainable Parameters

The total number of trainable parameters is:

$$
N_{\theta} =
(48 \times 128)+128+(128 \times 16)+16
$$

$$
\boxed{N_{\theta}=8336}
$$

The same parameters are shared across every cell in the grid,
making the update rule independent of the number of cells.

The final layer is initialized to zero so that the network
initially predicts zero residual updates.

## 4. Stochastic Cellular Updates

To prevent dependence on perfectly synchronized cellular behavior,
a stochastic binary mask is generated at each simulation step.

$$
M_{i,j}^{(t)} \sim \operatorname{Bernoulli}(p)
$$

where $p$ represents the probability of updating an individual cell.

The baseline update probability is:

$$
p=0.5
$$

The residual update is applied as:

$$
\widetilde{S}^{(t+1)} =
S^{(t)}+
M^{(t)} \odot \Delta S^{(t)}
$$

where $\odot$ denotes element-wise multiplication.

The same binary mask value is broadcast across all 16 channels
of an individual cell.

This introduces asynchronous cellular dynamics and encourages
robustness against irregular update sequences.

## 5. Living-Cell Masking

Cellular viability is determined by the alpha channel within
each cell's local neighborhood.

A cell is considered viable when at least one cell within its
$3 \times 3$ neighborhood exceeds an alpha threshold $\tau$.

$$
L_{i,j}(S)=
\mathbb{1}
\left[
\max_{(u,v)\in\mathcal{N}_{i,j}}
S_{\alpha,u,v}>\tau
\right]
$$

The baseline alpha threshold is:

$$
\tau=0.1
$$

The pre-update living mask is:

$$
L_{\text{pre}}^{(t)}=L(S^{(t)})
$$

The post-update living mask is:

$$
L_{\text{post}}^{(t)}=
L(\widetilde{S}^{(t+1)})
$$

The combined living mask is:

$$
A^{(t)} =
L_{\text{pre}}^{(t)}
\odot
L_{\text{post}}^{(t)}
$$

This mechanism restricts cellular growth to viable regions and
prevents spontaneous activation of distant inactive cells.

## 6. Complete Cellular Evolution

The complete state transition combines local perception,
neural adaptation, stochastic updates, and living-cell masking.

$$
\boxed{
S^{(t+1)} =
A^{(t)} \odot
\left[
S^{(t)}+
M^{(t)}\odot
\mathcal{A}_{\theta}
\left(\mathcal{Z}(S^{(t)})\right)
\right]
}
$$

The same transition function is repeatedly applied:

$$
S^{(0)}
\xrightarrow{f_{\theta}}
S^{(1)}
\xrightarrow{f_{\theta}}
S^{(2)}
\xrightarrow{f_{\theta}}
\cdots
\xrightarrow{f_{\theta}}
S^{(T)}
$$

Individual cells have no explicit knowledge of the target image,
absolute spatial coordinates, or global morphology.

Global organization emerges through repeated local interactions
governed by shared neural parameters.

## 7. Training Objective

The training objective is to evolve an initial seed into a
predefined target morphology.

The target image is represented as a normalized, premultiplied
RGBA tensor:

$$
Y \in [0,1]^{4 \times H \times W}
$$

Only the first four channels of the evolved cellular state
are directly supervised.

The visible state is extracted as:

$$
\widehat{Y}=S_{0:4}^{(T)}
$$

The reconstruction loss is defined using mean squared error:

$$
\mathcal{L}(\theta)=
\frac{1}{4HW}
\sum_{c=0}^{3}
\sum_{i=0}^{H-1}
\sum_{j=0}^{W-1}
\left(
S_{c,i,j}^{(T)}-Y_{c,i,j}
\right)^2
$$

Equivalently:

$$
\mathcal{L}(\theta)=
\frac{1}{4HW}
\left\|
S_{0:4}^{(T)}-Y
\right\|_F^2
$$

The optimization problem is:

$$
\theta^{*}=
\arg\min_{\theta}
\mathbb{E}_{T,M}
\left[\mathcal{L}(\theta)\right]
$$

where the expectation accounts for randomized evolution lengths
and stochastic cellular updates.

Gradients are propagated through the unrolled cellular simulation
using backpropagation through time (BPTT).

The parameters are optimized using Adam.

## 8. Computational Pipeline

```mermaid
flowchart TD
    A[Initial Cellular Seed] --> B[Cellular State]
    B --> C[Local Perception]
    C --> D[Identity and Sobel Filters]
    D --> E[48-Dimensional Perception]
    E --> F[Pointwise Convolution: 128]
    F --> G[ReLU Activation]
    G --> H[Pointwise Convolution: 16]
    H --> I[Residual State Update]
    I --> J[Stochastic Update Mask]
    J --> K[Living-Cell Mask]
    K --> L[Next Cellular State]
    L -->|Repeat| B
    L -->|Final Step| M[RGBA Projection]
    N[Target Image] --> O[MSE Loss]
    M --> O
    O --> P[Backpropagation Through Time]
    P --> Q[Parameter Optimization]
```

## 9. Baseline Configuration

| Parameter | Value |
|-----------|-------|
| Grid dimensions | 48 × 48 |
| Target image size | Up to 40 × 40 |
| Padding | 4 pixels minimum |
| State channels | 16 |
| Visible channels | 4 |
| Hidden state channels | 12 |
| Perception kernels | 3 |
| Perception dimensions | 48 |
| Neural hidden dimensions | 128 |
| Trainable parameters | 8,336 |
| Update probability | 0.5 |
| Alpha threshold | 0.1 |
| Evolution steps | Randomized, 64–96 |
| Loss function | Mean Squared Error |
| Optimizer | Adam |
| Framework | PyTorch |
| Hardware acceleration | CUDA |

## 10. Research Objectives

The project investigates the following properties of neural
cellular systems:

- Morphological growth from a single cellular seed.
- Emergence of global organization from local interactions.
- Spatial information propagation through hidden channels.
- Structural stability over extended simulation periods.
- Self-regeneration following localized cellular damage.
- Robustness against stochastic cellular updates.
- Generalization across different spatial grid dimensions.

## 11. Development Roadmap

### Phase I: Baseline Neural Cellular Automata

- [x] Target image preprocessing
- [x] Cellular state representation
- [x] Seed initialization
- [ ] Local perception
- [ ] Neural adaptation network
- [ ] Stochastic cellular updates
- [ ] Living-cell masking
- [ ] Differentiable training pipeline
- [ ] Morphological growth
- [ ] Structural stability
- [ ] Damage and regeneration training
- [ ] Model weight export

### Phase II: Interactive Visualization

- [ ] Browser-based simulation
- [ ] TypeScript inference implementation
- [ ] Interactive cellular damage
- [ ] Hidden-state visualization
- [ ] Real-time simulation controls
- [ ] WebGPU acceleration

### Phase III: High-Performance Simulation

- [ ] Native simulation engine in Rust or C++
- [ ] WebAssembly integration
- [ ] Cross-platform model serialization
- [ ] Computational performance benchmarking

### Phase IV: Extended Neural Cellular Systems

- [ ] High-resolution morphological generation
- [ ] Local Pattern Producing Network integration
- [ ] Conditional Neural Cellular Automata
- [ ] Multiple target morphologies
- [ ] Three-dimensional cellular environments
- [ ] Environmental interactions

## Technologies

| Technology | Purpose |
|------------|---------|
| Python | Model development and experimentation |
| PyTorch | Differentiable computation and optimization |
| NumPy | Numerical operations |
| Pillow | Image preprocessing |
| Matplotlib | Scientific visualization |
| CUDA | GPU acceleration |
| uv | Python dependency and environment management |

Future extensions may introduce TypeScript, WebGPU,
Rust, C++, WebAssembly, Three.js, and ASP.NET Core.

## References

1. Mordvintsev, A., Randazzo, E., Niklasson, E.,
   and Levin, M. (2020).
   [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/).
   Distill.

2. [Neural Cellular Automata: From Cells to Pixels](https://arxiv.org/html/2506.22899v3).

## Project Status

This project is an experimental implementation of differentiable
cellular systems, with an emphasis on mathematical foundations,
emergent behavior, and computational performance.

The long-term objective is to develop an interactive artificial
life laboratory that combines machine learning, computer graphics,
and high-performance systems programming.