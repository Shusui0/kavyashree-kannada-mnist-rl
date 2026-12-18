# Viva Questions & Answers: Kannada Digit Recognition & Maze RL

## Q1. What problem does your project solve?
It classifies handwritten Kannada digits (`0–9`) from `28x28` grayscale images using six ML/DL models, provides a live drawing window, and compares Q-learning vs SARSA on a simulated maze.

In detail, we train on `50,000` Kannada-MNIST images, tune on `10,000` validation images, evaluate once on both Kannada-MNIST test (`10,000`) and Dig-MNIST (`10,240`), and run a 9x9 maze RL experiment over 5 seeds.

For example, a user can draw a Kannada digit in Tkinter (`python src/run.py --demo`) and see the trained CNN classify it immediately.

---

## Q2. Why do you evaluate on Dig-MNIST in addition to Kannada-MNIST test?
To test generalization under **domain shift**—how well models handle digits written by different people with different pens and styles.

In detail, Kannada-MNIST train and test sets come from the same collection protocol, so models easily reach `92–97%`. Dig-MNIST was collected independently with noisier strokes and thicker/thinner writing, causing accuracy to drop across every model (`74.00%` best on Small CNN).

For example, an ANN scored `95.00%` on Kannada-MNIST test yet dropped to `66.41%` on Dig-MNIST, exposing overfitting to clean centering.

---

## Q3. What is the difference between KNN and Weighted KNN?
Regular KNN gives every neighbor an equal vote (`1`), whereas Weighted KNN gives closer neighbors a stronger vote (`1 / distance`).

In detail, when `k = 5` neighbors sit near a class boundary, regular KNN counts `3` distant neighbors equally against `2` very close neighbors. Weighted KNN (`weights="distance"`) lets the closest matching strokes dominate.

For example, Weighted KNN slightly beat regular KNN on validation (`0.9864` vs `0.9862`), Kannada-MNIST test (`0.9213` vs `0.9195`), and Dig-MNIST (`0.7158` vs `0.7136`).

---

## Q4. Why did PCA improve KNN and ANN while running much faster?
PCA removes redundant background pixels and correlated noise, keeping the main stroke directions in `75–100` numbers instead of `784`.

In detail, `28x28` images have many black border pixels that add distance noise in high dimensions (the curse of dimensionality). Projecting onto `75` training PCA components made `PCA_KNN` run `6x` faster (`29.27s` vs `185.32s`) and boosted test accuracy (`0.9310` vs `0.9195`).

For example, `PCA_KNN` (`0.7205`) even outperformed flat `ANN` (`0.6641`) on Dig-MNIST.

---

## Q5. How did you avoid data leakage when using PCA?
We fit `PCA` **only on the 50,000 training images**, then transformed validation, Kannada-MNIST test, and Dig-MNIST using those frozen training eigenvectors.

In detail, fitting PCA on all data combined would leak pixel covariance from test digits into the feature projection. Slicing the first `k` components from a training-only `PCA(n_components=150, svd_solver="full")` keeps Optuna fast without touching test data.

For example, Dig-MNIST pixel statistics never influence the PCA axes used during training.

---

## Q6. Why did the Small CNN beat ANN and KNN on both test sets (`97.08%` and `74.00%`)?
Because a CNN uses 2D convolution filters (`3x3` kernels) and max pooling, recognizing curved strokes regardless of small shifts in position.

In detail, flattening an image into a `784`-element vector for KNN or ANN destroys 2D neighbor relationships—shifting a digit by 2 pixels changes every input index. A CNN shares spatial weights across the whole `28x28` grid and builds hierarchical edge-to-shape features.

For example, `Small_CNN` (`74.00%`) beat raw `ANN` (`66.41%`) by nearly `7.6` percentage points on Dig-MNIST.

---

## Q7. What architecture does your Small CNN use?
Two `3x3` convolutional blocks (`1 -> 32 -> 64` channels) with BatchNorm, ReLU, `2x2` MaxPool, followed by Dropout (`0.3`) and two Linear layers (`3136 -> 128 -> 10`).

In detail, each `MaxPool2d(2)` halves image height and width (`28x28 -> 14x14 -> 7x7`), giving `64 * 7 * 7 = 3,136` flattened features before classification. BatchNorm stabilizes training on the RTX 4060 GPU.

For example, the saved checkpoint (`models/cnn_model.pt`) is lightweight and loads instantaneously for the live Tkinter demo.

---

## Q8. How does the drawing demo work without blocking `python src/run.py`?
Default `python src/run.py` runs training, evaluation, and RL cleanly without opening a GUI; passing `--demo` launches the Tkinter + PIL canvas using the saved CNN model.

In detail, `demo.py` draws white strokes on a `280x280` black PIL image alongside the Tkinter canvas, resizes with `Image.Resampling.LANCZOS` to `28x28`, scales pixels to `[0, 1]`, and runs `SmallCNN` inference on release or button click.

For example, matching the training normalization (`0` background, `1` white stroke) ensures user drawings match Kannada-MNIST format.

---

## Q9. How did you prevent overfitting in ANN and Small CNN?
We used Dropout, AdamW weight decay, BatchNorm, and validation accuracy early stopping inside every training run.

In detail, if validation accuracy fails to improve for `4–6` epochs, training stops and restores the best validation checkpoint weights rather than memorizing training noise.

For example, `ANN` and `Small_CNN` reached `0.9899` and `0.9955` validation accuracy cleanly without training-epoch bloat.

---

## Q10. How did Optuna and your time budget control tuning?
Optuna searched hyperparameters with a `15`-trial no-improvement early stopper and a 100-minute hard project timer.

In detail, `KNN` and `Weighted_KNN` stopped early at `16` trials once `k=5, euclidean` converged, and all 6 models plus maze RL finished in `916.93` seconds (`~15.3` minutes), well under the `100`-minute cap.

For example, checkpoints in `results/checkpoint.json` let `python src/run.py` resume completed models without repeating work.

---

## Q11. Why report both accuracy and macro F1?
Accuracy counts total right predictions, while macro F1 averages precision-recall balance equally across all 10 digits (`0–9`).

In detail, if a model struggles on two visually similar Kannada digits (like `3` and `7` or `6` and `9`), macro F1 drops immediately alongside the confusion matrix diagonal.

For example, `Small_CNN` achieved `0.9708` accuracy and `0.9706` macro F1, showing consistent performance across all 10 digits.

---

## Q12. What is the maze RL problem, and is it real robot hardware?
It is a **simulated 9x9 discrete grid maze** where an agent learns to walk from `(0, 0)` to `(8, 8)` without hitting walls, not real robot navigation.

In detail, valid moves cost `-1`, bumping into a wall or boundary returns the agent to its previous cell with `-5`, and reaching `(8, 8)` awards `+50` and ends the episode.

For example, `rl_maze_paths.png` plots the exact shortest path discovered around the maze walls.

---

## Q13. Compare Q-learning vs SARSA results in your maze experiment.
Both achieved a `100%` solve rate across all 5 seeds over 600 episodes, with Q-learning scoring slightly higher average reward (`30.212` vs `29.578`).

In detail, Q-learning updates off-policy using `max_a' Q(s', a')`, learning the optimal path reward regardless of random wall bumps during epsilon-greedy exploration (`std = 0.310`). SARSA updates on-policy using the exploratory move actually taken (`std = 1.151`).

For example, because there are no permanent fatal cliffs in the maze (just `-5` wall bumps), Q-learning's optimistic update converges slightly tighter.

---

## Q14. Why test RL over 5 random seeds?
Because random exploration (`epsilon`) and random tie-breaking can vary from run to run.

In detail, averaging 600-episode reward curves across 5 seeds (`42, 101, 202, 303, 404`) and plotting +/- 1 standard deviation bands confirms reliable convergence on every run.

For example, both algorithms reached `100%` solve rate in the final 100 episodes across all 5 seeds.

---

## Q15. How would you boost Dig-MNIST accuracy (`74%`) further?
Add data augmentation (small random rotations, shifts, zoom, and elastic stroke thickness variation) during CNN training.

In detail, Dig-MNIST writers use thicker/thinner pens and slightly off-center digits compared to Kannada-MNIST. Augmenting training batches teaches the CNN invariance to stroke width and slight shifts without leaking test data.

For example, random `+/- 10` degree rotation and `2`-pixel translation directly bridge handwriting style shifts.
