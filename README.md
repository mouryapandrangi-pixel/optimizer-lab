# Optimizer Lab

A 7-day, from-scratch exploration of **first-order optimization algorithms**, **numerical stability**, and **neural networks** implemented purely in **NumPy** (with `scikit-learn` used solely for downloading and splitting MNIST).

---

## Project Overview

Optimizer Lab progresses step by step from visualizing gradient descent on a 2D quadratic bowl to running a controlled, multi-seed comparison of **SGD**, **Momentum**, and **Adam** on a handwritten-digit neural network built completely from scratch — without PyTorch, TensorFlow, or Keras.

### Why I Built This
I love math and computer science, and I wanted to take calculus, linear algebra and stability analysis out of the textbook and make them run.

I started with gradient descent on a simple 2D bowl, where you can watch a learning rate converge, oscillate or blow up. From there I added Momentum and Adam, then built a neural network and its backpropagation from scratch in NumPy, checking gradients numerically along the way.

The last step was a comparison of SGD, Momentum and Adam on MNIST across three random seeds. Momentum scored highest in my setup, though SGD's best learning rate sat at the edge of my search, so I don't treat that as the final word.

### Motivation & Objectives
- Build true mathematical intuition for how optimization algorithms move across curved loss landscapes.
- Spot-check analytical gradients against central finite differences before training.
- Practice reproducible, leak-free experimental methodology: fixed random seeds, validation-only hyperparameter tuning, identical initial parameters and mini-batch orderings, and an untouched test set.
- Understand both the strengths and limitations of linear classifiers, shallow neural networks, and common optimizers.

### Key Features
- **From-scratch optimizers:** Vanilla Gradient Descent, Momentum, and Adam (both for 2D mathematical objectives and multi-layer neural-network parameter dictionaries).
- **Stability diagnostics:** Automated detection of convergence, persistent oscillation, divergence, and non-finite/overflow values.
- **From-scratch ML models:** Numerically stable Softmax Regression (`7,850` params) and a one-hidden-layer ReLU neural network (`50,890` params) with full backpropagation.
- **Mandatory numerical gradient checking:** Central finite-difference verification passing with relative errors below `3e-9`.
- **Controlled 3-seed benchmark:** Identical initialization, identical mini-batch permutations, validation-only LR search, and raw JSON result logging.
- **Automated testing:** `48` passing `pytest` tests covering math, stability checks, gradients, fairness controls, and reproducibility.

---

## Project Structure

```text
optimizer lab/
├── optimizers.py                         # Days 1–2: f, grad, gradient_descent, momentum, adam
├── plot_gd.py                            # Day 1: GD learning-rate experiments & plots
├── compare_optimizers.py                 # Day 2: 2D trajectory & loss comparison
├── day3_experiments.py                   # Day 3: LR sensitivity, Momentum beta, steepness
├── softmax_regression.py                 # Day 4: stable softmax, cross-entropy, SoftmaxRegression
├── train_mnist.py                        # Day 4: MNIST loader/cache, grad check, training, plots
├── neural_network.py                     # Day 5: ReLU, OneHiddenLayerNN, backprop, grad check
├── train_neural_network.py               # Day 5: NN training, evaluation, baseline comparison
├── nn_optimizers.py                      # Day 6: SGD, Momentum, Adam parameter-dict optimizers
├── day6_experiment.py                    # Day 6: 3-seed controlled benchmark & plots
├── requirements.txt                      # Pinned Python dependencies
├── .gitignore                            # Ignores caches, virtualenvs, data/, and OS files
├── README.md                             # Project documentation
├── gd_lr_0.05.png                        # Preserved original Day 1 plot
├── gd_comparison.png                     # Preserved original Day 1 plot
├── y_over_steps.png                      # Preserved original Day 1 plot
├── data/                                 # Local MNIST cache (gitignored)
├── plots/
│   ├── gd_lr_0.05_contour.png            # Day 1: equal-aspect contour path (lr=0.05)
│   ├── gd_loss_vs_iteration.png          # Day 1: loss vs. iteration (log scale)
│   ├── gd_comparison.png                 # Day 1: 2×2 trajectory comparison
│   ├── y_over_steps_log.png              # Day 1: |y| vs. iteration (log scale)
│   ├── compare_gd_momentum_adam_contour.png  # Day 2: 2D trajectory comparison
│   ├── compare_gd_momentum_adam_loss.png     # Day 2: 2D loss comparison
│   ├── day3/
│   │   ├── lr_vs_final_loss.png
│   │   ├── loss_vs_iteration_by_lr.png
│   │   ├── momentum_beta_comparison.png
│   │   └── objective_steepness_comparison.png
│   ├── day4/
│   │   ├── loss_vs_epoch.png
│   │   ├── val_accuracy_vs_epoch.png
│   │   ├── correct_predictions.png
│   │   ├── incorrect_predictions.png
│   │   └── selected_probabilities.png
│   ├── day5/
│   │   ├── loss_vs_epoch.png
│   │   ├── val_accuracy_vs_epoch.png
│   │   ├── correct_predictions.png
│   │   ├── incorrect_predictions.png
│   │   └── selected_probabilities.png
│   └── day6/
│       ├── day6_results.json
│       ├── mean_train_loss_vs_epoch.png
│       ├── mean_val_loss_vs_epoch.png
│       ├── mean_val_accuracy_vs_epoch.png
│       ├── learning_rate_comparison.png
│       ├── test_accuracy_by_seed.png
│       ├── training_time_comparison.png
│       └── summary_comparison.png
└── tests/
    ├── test_optimizers.py                # Days 1–2 tests (14)
    ├── test_day3_experiments.py          # Day 3 tests (9)
    ├── test_day4_softmax.py              # Day 4 tests (9)
    ├── test_day5_neural_network.py       # Day 5 tests (9)
    └── test_day6_optimizer_comparison.py # Day 6 tests (7)
```

---

## Mathematical Foundations

### 1. Test Objectives & Stability (Days 1–3)
Primary anisotropic quadratic bowl (10× steeper in $y$ than $x$) and steep variant (100× steeper in $y$):

$$f(x, y) = x^2 + 10y^2, \qquad \nabla f(x, y) = (2x, 20y)$$

$$f_{\text{steep}}(x, y) = x^2 + 100y^2, \qquad \nabla f_{\text{steep}}(x, y) = (2x, 200y)$$

For a quadratic coordinate with curvature $\lambda$, vanilla Gradient Descent multiplies the coordinate by $(1 - \eta \lambda)$ each step, so convergence requires:

$$|1 - \eta \lambda| < 1 \iff 0 < \eta < \frac{2}{\lambda_{\max}}$$

- On $x^2 + 10y^2$ ($\lambda_{\max} = 20$): **$0 < \eta < 0.10$**. At $\eta = 0.11$, $y$ is multiplied by $-1.20$ every step and diverges exponentially.
- On $x^2 + 100y^2$ ($\lambda_{\max} = 200$): **$0 < \eta < 0.01$**.

For heavy-ball **Momentum** ($v_t = \beta v_{t-1} + \lambda y_{t-1}$, $y_t = y_{t-1} - \eta v_t$), the stability region widens to:

$$0 < \eta < \frac{2(1 + \beta)}{\lambda_{\max}}$$

With $\beta = 0.9$, that yields $\eta < 0.19$ ($10y^2$) and $\eta < 0.019$ ($100y^2$). In the underdamped regime (complex conjugate roots), $|r| = \sqrt{\beta}$ independent of $\eta$ and $\lambda$, explaining why multiple Momentum learning rates share a similar decay envelope.

### 2. Optimizer Update Equations
Given parameter vector $\theta$ and gradient $g_t = \nabla L(\theta_{t-1})$:

#### Gradient Descent / Mini-batch SGD

```math
\theta_t = \theta_{t-1} - \eta g_t
```

#### Momentum ($\beta = 0.9$, $v_0 = 0$)

```math
\begin{aligned}
v_t &= \beta v_{t-1} + g_t \\
\theta_t &= \theta_{t-1} - \eta v_t
\end{aligned}
```

Retains a decaying memory of past gradients, accelerating along shallow directions while carrying inertia that can overshoot.

#### Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$, $m_0 = v_0 = 0$, 1-indexed $t$)

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
\end{aligned}
```

Tracks both the mean direction ($m_t$) and uncentered variance ($v_t$) per parameter. Bias correction compensates for zero initialization during early steps.

### 3. Softmax & Cross-Entropy Loss
Row-wise subtraction of $\max_k Z_{ik}$ prevents floating-point overflow without changing the probabilities:

$$P_{ij} = \frac{\exp(Z_{ij} - \max_k Z_{ik})}{\sum_c \exp(Z_{ic} - \max_k Z_{ik})}$$

Average cross-entropy loss clips probabilities below at $\varepsilon = 10^{-12}$ to prevent $\log(0)$:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \log \max(P_{i, y_i}, \varepsilon)$$

### 4. ReLU Activation & Derivative

```math
\begin{aligned}
\text{ReLU}(z) &= \max(0, z) \\
\text{ReLU}'(z) &= \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}
\end{aligned}
```

### 5. Backpropagation (One-Hidden-Layer Network)
Forward pass:

```math
\begin{aligned}
Z_1 &= X W_1 + b_1 \\
A_1 &= \text{ReLU}(Z_1) \\
Z_2 &= A_1 W_2 + b_2 \\
P &= \text{softmax}(Z_2)
\end{aligned}
```

Backward pass (for batch size $N$, using pre-update weights):

```math
\begin{aligned}
dZ_2 &= \frac{P - Y}{N} \\
dW_2 &= A_1^\top dZ_2 \\
db_2 &= \sum_{i=1}^{N} dZ_{2, i} \\
dA_1 &= dZ_2 W_2^\top \\
dZ_1 &= dA_1 \odot \text{ReLU}'(Z_1) \\
dW_1 &= X^\top dZ_1 \\
db_1 &= \sum_{i=1}^{N} dZ_{1, i}
\end{aligned}
```

### 6. Numerical Gradient Checking
Every model verifies analytical gradients on small synthetic batches using central finite differences ($h = 10^{-5}$, `float64`):

```math
\begin{aligned}
\frac{\partial L}{\partial \theta} &\approx \frac{L(\theta + h) - L(\theta - h)}{2h} \\
\text{relative error} &= \frac{|g_{\text{ana}} - g_{\text{num}}|}{\max(|g_{\text{ana}}|, |g_{\text{num}}|, 10^{-12})}
\end{aligned}
```

- Day 4 (`SoftmaxRegression`): max relative error **`4.635e-10`** (tolerance `1e-6`).
- Day 5 (`OneHiddenLayerNN`, checked safely away from ReLU's kink at `0` with `min|Z1| = 1.724e-01`): max relative error **`2.537e-09`** (tolerance `1e-6`).

---

## MNIST Model Architectures

All MNIST experiments share the exact cached split (`data/mnist_splits.npz`, downloaded once via `fetch_openml("mnist_784", version=1)` and normalized to `float32` in `[0, 1]`):
- **Training set:** `55,000` images (stratified split from first `60,000`, `random_state=42`)
- **Validation set:** `5,000` images (used for learning-rate selection and monitoring)
- **Test set:** `10,000` images (canonical last `10,000`, never used for training or tuning)

| Model | Type | Architecture | Parameters | Initialization |
| :--- | :--- | :--- | ---: | :--- |
| Day 4: `SoftmaxRegression` | Linear classifier (no hidden layer) | `784 → 10` (Softmax) | `7,850` | `W ~ N(0, 0.01²)`, `b = 0` |
| Day 5–6: `OneHiddenLayerNN` | Fully connected NN | `784 → 64 (ReLU) → 10 (Softmax)` | `50,890` | He `W1`, `W2 ~ N(0, 1/64)`, `b1 = b2 = 0` |

> An **architecture** defines what function maps inputs to predictions (`784 → 64 → 10`); an **optimizer** defines how its weights are updated using gradients (`SGD`, `Momentum`, `Adam`).

---

## Experimental Results

### Days 1–2: 2D Quadratic Optimization (`f(x, y) = x² + 10y²`, `start = (8, 3)`)

- **Day 1 — GD Learning-Rate Sweep (`50` steps):**

| `lr` | `y` multiplier (`1 - 20·lr`) | Final Loss | Final `(x, y)` | Behavior |
| ---: | ---: | ---: | :--- | :--- |
| `0.01` | `0.80` | `8.4877` | `(2.9134, 4.28e-05)` | Slow smooth decay |
| `0.05` | `0.00` | `0.0017` | `(0.0412, 0.0000)` | Hits `y = 0` in 1 step |
| `0.09` | `-0.80` | `1.72e-07` | `(3.92e-04, 4.28e-05)` | Damped oscillation |
| `0.11` | `-1.20` | `7.45e+09` | `(3.22e-05, 2.73e+04)` | Exponential divergence |

- **Day 2 — Shared `lr = 0.01` Comparison (`50` steps):** GD finished at loss `8.4877`; Momentum (`beta = 0.9`) dipped to `0.0333` at step `37` and finished at `0.4336`; Adam finished at `119.3431` (moving ~`lr = 0.01` per coordinate per step due to gradient normalization).

![Day 1 Learning-Rate Comparison](plots/gd_comparison.png)
![Day 2 Trajectory Comparison](plots/compare_gd_momentum_adam_contour.png)

### Day 3: Stability, Momentum $\beta$, and Steepness (`100` steps from `(8, 3)`)
- Confirmed exact GD stability boundaries: `lr < 0.10` on `x² + 10y²` and `lr < 0.01` on `x² + 100y²`.
- Confirmed Momentum (`beta = 0.9`) stays stable past GD's limit (`lr = 0.11` on `10y²` gave loss `0.0016`; `lr = 0.011` on `100y²` gave loss `0.0152`).
- In this experiment, Adam produced the same reported endpoint `(7.0220, 2.0624)` to four decimal places on both `x² + 10y²` and `x² + 100y²` at `lr = 0.01`. This illustrates approximate per-coordinate scale invariance in this setup. The epsilon term in Adam's denominator means this invariance is not exact in general.
- Confirmed `beta = 0.0` matches GD bit-for-bit, while `beta = 0.99` overshoots heavily (`loss = 0.6634` vs. `0.0019` for `beta = 0.9`).

![Day 3 Momentum Beta Sensitivity](plots/day3/momentum_beta_comparison.png)
![Day 3 Objective Steepness Comparison](plots/day3/objective_steepness_comparison.png)

### Days 4–5: MNIST Baseline Comparison (`batch_size = 128`, `lr = 0.1`, `5` epochs, SGD, `seed = 42`)

| Model | Parameters | Val Loss | Val Acc | Test Loss | Test Acc | Errors (`N=10,000`) | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 4: Softmax Regression | `7,850` | `0.3274` | `90.88%` | `0.3018` | `91.63%` | `837` | `0.34` |
| Day 5: 1-Hidden-Layer NN | `50,890` | `0.1976` | `94.34%` | `0.1772` | `94.87%` | `513` | `0.60` |

![Day 4 Selected Prediction Probabilities](plots/day4/selected_probabilities.png)
![Day 5 Validation Accuracy vs. Epoch](plots/day5/val_accuracy_vs_epoch.png)

### Day 6: Controlled Optimizer Comparison (`784 → 64 → 10`, `3` seeds: `42, 123, 2026`)

**Fairness controls:** Identical initial parameters `(W1, b1, W2, b2)` per seed, identical mini-batch permutations per `(seed, epoch)`, identical dataset split, and validation-only learning-rate selection (`5` epochs per candidate, zero non-finite runs):
- **SGD** grid `[0.01, 0.05, 0.1, 0.2]` → selected **`0.2`** (mean val loss `0.1453`)
- **Momentum** (`beta=0.9`) grid `[0.001, 0.01, 0.05, 0.1]` → selected **`0.1`** (mean val loss `0.1113`)
- **Adam** (`beta1=0.9, beta2=0.999, eps=1e-8`) grid `[0.0001, 0.0003, 0.001, 0.003, 0.01]` → selected **`0.003`** (mean val loss `0.1094`)

**Final 10-epoch results (`batch_size = 128`, `4,300` updates/run, mean ± std across 3 seeds):**

| Optimizer | `lr` | Val Loss (ep10) | Val Acc (ep10) | Test Acc | Test Loss | Training Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD | `0.2` | `0.1162 ± 0.0048` | `96.53% ± 0.20%` | **`96.90% ± 0.15%`** | `0.1025 ± 0.0040` | `1.89 ± 0.38` |
| **Momentum** | **`0.1`** | **`0.1029 ± 0.0035`** | **`97.33% ± 0.23%`** | **`97.49% ± 0.21%`** | **`0.0947 ± 0.0048`** | **`1.56 ± 0.01`** |
| Adam | `0.003` | `0.1137 ± 0.0102` | `96.93% ± 0.31%` | **`97.26% ± 0.21%`** | `0.0992 ± 0.0060` | `1.96 ± 0.01` |

*Per-seed test accuracies:*
- SGD: `96.94%`, `97.06%`, `96.70%`
- Momentum: `97.45%`, `97.25%`, `97.77%`
- Adam: `97.13%`, `97.10%`, `97.55%`

**Interpretation:** In this specific setup, **Momentum (`lr = 0.1, beta = 0.9`)** achieved the highest mean test accuracy (`97.49% ± 0.21%`), lowest mean test loss (`0.0947 ± 0.0048`), lowest final validation loss (`0.1029 ± 0.0035`), and fastest mean training time (`1.56 ± 0.01 s`). Notably, **Adam** hit the lowest single-epoch mean validation loss at **epoch 8** (`0.1009 ± 0.0030`) before mild overfitting raised it to `0.1137` by epoch 10, and **SGD** had the tightest test-accuracy spread (`± 0.15%`). These conclusions apply **only** to this model, dataset, hyperparameter grids, and training budget — no optimizer is universally best.

![Day 6 Learning-Rate Search](plots/day6/learning_rate_comparison.png)
![Day 6 Mean Validation Loss](plots/day6/mean_val_loss_vs_epoch.png)
![Day 6 Mean Validation Accuracy](plots/day6/mean_val_accuracy_vs_epoch.png)
![Day 6 Test Accuracy by Seed](plots/day6/test_accuracy_by_seed.png)
![Day 6 Summary Dashboard](plots/day6/summary_comparison.png)

---

## Limitations
- **Grid edges in Day 6:** SGD (`0.2`) and Momentum (`0.1`) selected the top boundary of their specified grids; larger learning rates were not tested. Only Adam's grid cleanly bracketed its U-shaped minimum (`0.003`).
- **5-epoch LR selection vs. 10-epoch evaluation:** In Day 6, learning-rate candidates were selected using `5` epochs per candidate, while the final optimizer comparison ran for `10` epochs. Therefore, a learning rate selected as best over `5` epochs is not necessarily optimal over the full `10`-epoch training period.
- **Small seed count (`n = 3`):** Means and population standard deviations (`ddof=0`) summarize three seeds, not a large statistical sample.
- **Model & dataset scope:** Flattened `784`-pixel inputs ignore 2D spatial structure (unlike CNNs), and experiments use no regularization, dropout, or learning-rate schedules.
- **Timing noise:** SGD's first run (`seed = 42`) took `2.40 s` vs. `1.49–1.77 s` on later runs due to warm-up/system jitter.
- **Non-uniform baseline:** Day 5's `94.87%` result is a single 5-epoch SGD run (`lr = 0.1`), separate from Day 6's 3-seed, 10-epoch runs.

---

## Reproducibility & Usage

### Install Dependencies
```bash
python3 -m pip install -r requirements.txt
```

### Run Experiments
```bash
python3 plot_gd.py                # Day 1: GD stability plots
python3 compare_optimizers.py     # Day 2: 2D GD vs. Momentum vs. Adam
python3 day3_experiments.py       # Day 3: LR, beta, and steepness experiments
python3 train_mnist.py            # Day 4: Download/cache MNIST & train Softmax Regression
python3 train_neural_network.py   # Day 5: Train 784->64->10 NN (reuses cached MNIST)
python3 day6_experiment.py        # Day 6: 3-seed controlled comparison (reuses cached MNIST)
```

*(Note: `train_mnist.py` downloads MNIST once via OpenML and caches it in `data/mnist_splits.npz` so later scripts run offline.)*

### Run Automated Tests
```bash
python3 -m pytest -v
```
Latest verified run: **`48 passed in 9.08s`**.

---

## Technologies Used
- **Python 3.13**
- **NumPy** (`2.3.4`) — all math, optimizers, activations, loss, backpropagation, and gradient checking
- **Matplotlib** (`3.10.8`) — all visualizations
- **scikit-learn** (`1.10.0`) — **only** for `fetch_openml` and `train_test_split`
- **pytest** (`9.2.0`) — automated testing
