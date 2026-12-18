# Project 2 Report: Kannada Handwritten Digit Recognition & Maze Solver RL

## 1. What This Project Does

This project recognizes handwritten Kannada digits (`0` to `9`) from 28x28 grayscale images, compares six classical and deep learning models (including PCA dimension reduction), provides an interactive drawing demo, and solves a simulated maze using reinforcement learning.

Kannada digits have curved strokes that vary widely across writers. We train our models on the official Kannada-MNIST training set, test them once on the official Kannada-MNIST test set, and also test them on **Dig-MNIST**—an out-of-distribution test set written by different volunteers with different writing styles.

For example, when a user draws a Kannada digit in the Tkinter window (`python src/run.py --demo`), the trained CNN resizes the drawing to `28x28` pixels and outputs the predicted digit (`0–9`) along with confidence.

---

## 2. Dataset & Honest Class Counts

We use the official **Kannada-MNIST** and **Dig-MNIST** `.npz` datasets created by Vinay Uday Prabhu.

Before any training, we check exact image shapes (`28x28` uint8 scaled to `[0, 1]`) and class counts. The `60,000` training images are split using `StratifiedShuffleSplit` into **50,000 training images** (`5,000` per digit `0–9`) and **10,000 validation images** (`1,000` per digit) for Optuna tuning. The **10,000 Kannada-MNIST test images** (`1,000` per digit) and **10,240 Dig-MNIST images** (`1,024` per digit) remain completely untouched until the single final evaluation at the end.

For example, every digit `0` through `9` has an identical `10%` share across train, validation, Kannada-MNIST test, and Dig-MNIST, so accuracy and macro F1 reflect balanced performance.

---

## 3. PCA & Avoiding Data Leakage

We apply Principal Component Analysis (**PCA**) before **KNN** and **ANN** to compress each `784`-pixel (`28x28`) image into fewer informative features.

To prevent data leakage, `PCA` is fit **only on the 50,000 training images**, never on validation, Kannada-MNIST test, or Dig-MNIST. Fitting PCA on the training split lets Optuna choose the best component count (`k = 75` for `PCA_KNN`, `k = 100` for `PCA_ANN`) using validation accuracy while keeping test sets unseen.

For example, `PCA_KNN` drops 784 raw pixels down to `75` components, cutting tuning time from `185.32s` down to `29.27s` (`6x` faster) while actually raising Kannada-MNIST test accuracy from `0.9195` to `0.9310`.

---

## 4. Models, GPU Training, and Budget Control

We train six models: **KNN**, **Weighted KNN** (`distance` weights), **PCA + KNN**, **ANN** (PyTorch MLP), **PCA + ANN**, and a **Small CNN** (PyTorch 2D convolutional network).

All neural networks train on the **NVIDIA GeForce RTX 4060 (8GB)** with PyTorch CUDA, AdamW optimizer, BatchNorm, Dropout, and per-epoch validation early stopping. Hyperparameters are tuned with **Optuna**, stopping each study after **15 consecutive trials without improvement** and bounded by a 100-minute hard timer with checkpoints (full run finished in **916.93 seconds** / ~15.3 minutes).

For example, KNN and Weighted KNN both stopped early after 16 trials, while the GPU Small CNN finished 20 trials in `270.9s` and achieved `0.9955` validation accuracy.

---

## 5. Final Test Results (Kannada-MNIST Test & Dig-MNIST, Evaluated Once)

| Model | Val Acc | Kannada-MNIST Test Acc | Kannada-MNIST Macro F1 | Dig-MNIST Acc | Dig-MNIST Macro F1 |
|---|---:|---:|---:|---:|---:|
| Small_CNN (PyTorch GPU) | **0.9955** | **0.9708** | **0.9706** | **0.7400** | **0.7404** |
| PCA_ANN (k=100, GPU) | 0.9900 | 0.9505 | 0.9503 | 0.6798 | 0.6730 |
| ANN (raw 784, GPU) | 0.9899 | 0.9500 | 0.9498 | 0.6641 | 0.6572 |
| PCA_KNN (k=75) | 0.9877 | 0.9310 | 0.9308 | 0.7205 | 0.7157 |
| Weighted_KNN | 0.9864 | 0.9213 | 0.9210 | 0.7158 | 0.7129 |
| KNN | 0.9862 | 0.9195 | 0.9193 | 0.7136 | 0.7110 |

**Key insights:**
1. **Small CNN leads both datasets** (`97.08%` on Kannada-MNIST test and `74.00%` on harder Dig-MNIST) because 2D convolutions capture spatial stroke shapes even when digits shift slightly.
2. **PCA improved both KNN and ANN:** `PCA_KNN` beat raw `KNN` and `Weighted_KNN` on both Kannada-MNIST (`0.9310` vs `0.9195`) and Dig-MNIST (`0.7205` vs `0.7136`), and `PCA_ANN` beat raw `ANN` (`0.9505` vs `0.9500`; `0.6798` vs `0.6641`).
3. **Domain shift on Dig-MNIST:** Accuracy drops from `97%` to `74%` on Dig-MNIST because those digits were collected under different writing conditions and noise; interestingly, `PCA_KNN` (`0.7205`) generalized better than flat `ANN` (`0.6641`) on Dig-MNIST because dense MLP weights memorize exact pixel locations more easily.

---

## 6. Interactive Drawing Demo (`src/demo.py`)

Running `python src/run.py --demo` opens a `280x280` Tkinter black canvas where the user draws a Kannada digit with the mouse.

When the mouse button is released or `Predict` is clicked, PIL downscales the drawing cleanly (`LANCZOS`) to `28x28`, normalizes pixels to `[0, 1]`, and runs the saved `models/cnn_model.pt` checkpoint to show the predicted digit (`0–9`) and softmax confidence.

For example, we verified `SmallCNN` loaded from `models/cnn_model.pt` predicts Dig-MNIST samples `[0, 1, 2, 3, 4]` as `[0, 1, 2, 3, 4]` correctly.

---

## 7. Reinforcement Learning: Maze Solver (Simulation)

> **Important Note:** The 9x9 maze is a **discrete grid simulation** built to compare Q-learning and SARSA over 5 random seeds, not physical robot navigation.

The simulated agent starts at `(0, 0)` and searches for the exit at `(8, 8)` inside a 9x9 maze (`src/rl_maze.py`) with wall-bump penalties (`-5`), step costs (`-1`), and exit reward (`+50`). We trained **600 episodes** across **5 random seeds** (`42, 101, 202, 303, 404`).

| Algorithm | Mean Reward (Last 100 Episodes) | Std Across 5 Seeds | Solve Rate (Last 100) |
|---|---:|---:|---:|
| Q-learning | **30.212** | 0.310 | 100.0% |
| SARSA | 29.578 | 1.151 | 100.0% |

For example, both algorithms achieve a `100%` solve rate on every seed, with Q-learning reaching slightly higher average training reward (`30.212` vs `29.578`) because off-policy updates ignore exploratory wall bumps made under epsilon-greedy action selection.

---

## 8. Plots Saved in `results/`
- `model_comparison.png`: Bar chart comparing Kannada-MNIST Test vs Dig-MNIST accuracy across all 6 models.
- `pca_variance.png`: Cumulative variance explained by PCA components (fit on training split only).
- `confusion_matrices.png`: 10x10 confusion matrices for `Small_CNN` on Kannada-MNIST Test and Dig-MNIST.
- `rl_reward_per_episode.png`: Q-learning vs SARSA mean +/- std reward across 5 seeds.
- `rl_maze_paths.png`: Learned maze solution paths from Start `(0,0)` to Goal `(8,8)`.
