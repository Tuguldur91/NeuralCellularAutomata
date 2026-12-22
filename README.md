# Neural Cellular Automata (NCA)

Neural Cellular Automata extend classical cellular automata by
replacing predefined transition rules with a learnable neural network.

Through repeated local interactions, cells learn to form complex
global structures from a single initial seed.

## Architecture

<p align="center">
  <img src="assets/pipeline.jpeg" width="800" alt="NCA Architecture">
</p>

### 1. Cellular State

The cellular grid is represented as a tensor:

$$
S^{(t)} \in \mathbb{R}^{C \times H \times W}
$$

Each cell contains a 16-dimensional state vector:

$$
s_{i,j}^{(t)} = [r,g,b,\alpha,h_1,\ldots,h_{12}]^T
$$

- **RGB (3 channels):** Visible color.
- **Alpha (1 channel):** Opacity and cellular viability.
- **Hidden states (12 channels):** Internal memory and information propagation.

Initially, only the center cell is active, while all remaining
cells are initialized to zero.

### 2. Local Perception

Each cell perceives its surrounding $3 \times 3$ neighborhood
using three fixed convolution kernels.

$$
K_I =
\begin{bmatrix}
0&0&0\\
0&1&0\\
0&0&0
\end{bmatrix}
$$

$$
K_x = \frac{1}{8}
\begin{bmatrix}
-1&0&1\\
-2&0&2\\
-1&0&1
\end{bmatrix}
\qquad
K_y = K_x^T
$$

The identity kernel preserves the current state, while the Sobel
kernels extract horizontal and vertical spatial gradients.

Applying these kernels independently to each channel produces
a 48-dimensional perception vector per cell.

$$
P^{(t)}=\mathcal{Z}(S^{(t)})
\in \mathbb{R}^{3C \times H \times W}
$$

### 3. Neural Update Rule

A lightweight neural network processes each cell's perception
vector and predicts a residual state update.

$$
\Delta s = W_2\mathrm{ReLU}(W_1p+b_1)+b_2
$$

| Layer | Input | Output |
|---|---:|---:|
| Perception | 16 | 48 |
| Pointwise Conv + ReLU | 48 | 128 |
| Pointwise Conv | 128 | 16 |

The network contains **8,336 trainable parameters**, shared
across all cells regardless of grid dimensions.

### 4. Stochastic Updates and Cellular Viability

A random binary mask introduces asynchronous cellular updates:

$$
M_{i,j}^{(t)} \sim \mathrm{Bernoulli}(0.5)
$$

Cellular viability is determined by the maximum alpha value
within the local neighborhood:

$$
L_{i,j}(S)=
\mathbb{1}\left[
\max_{(u,v)\in\mathcal{N}_{i,j}}
S_{\alpha,u,v}>0.1
\right]
$$

The combined pre-update and post-update living mask $A^{(t)}$
restricts cellular growth to viable regions.

### 5. Cellular Evolution

The complete state transition is defined as:

$$
S^{(t+1)} =
A^{(t)} \odot
\left[
S^{(t)}+
M^{(t)}\odot
\mathcal{A}_{\theta}(\mathcal{Z}(S^{(t)}))
\right]
$$

The same neural update rule is repeatedly applied:

$$
S^{(0)} \rightarrow S^{(1)} \rightarrow
\cdots \rightarrow S^{(T)}
$$

Global morphology emerges through repeated local interactions
without centralized control.

### 6. Training Objective

The visible RGBA channels of the evolved state are compared
against a target image $Y$ using mean squared error.

$$
\mathcal{L}(\theta)=
\frac{1}{4HW}
\left\|S_{0:4}^{(T)}-Y\right\|_F^2
$$

The optimization objective is:

$$
\theta^* =
\underset{\theta}{\mathrm{argmin}}
\mathbb{E}_{T,M}[\mathcal{L}(\theta)]
$$

Gradients are propagated through the unrolled cellular simulation
using backpropagation through time (BPTT).

## References

- [Growing Neural Cellular Automata (2020)](https://distill.pub/2020/growing-ca/)
- [Neural Cellular Automata: From Cells to Pixels](https://arxiv.org/html/2506.22899v3)