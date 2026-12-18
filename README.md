# Kannada Handwritten Digit Recognition & Maze Solver RL

**Author:** Kavyashree C D  
**Folder:** `ml-projects/Kavyashree_C_D/` (fully self-contained)

## Overview
1. **Supervised ML / DL:** Classify handwritten Kannada digits (`0–9`) on Kannada-MNIST and test generalization on Dig-MNIST, comparing KNN, Weighted KNN, PCA + KNN, PyTorch ANN, PCA + ANN, and a small PyTorch CNN on GPU.
2. **Interactive Demo:** Tkinter + PIL drawing canvas predicting drawn Kannada digits in real time using the trained CNN.
3. **Reinforcement Learning (Simulation):** Compare Q-learning and SARSA over 5 random seeds in a simulated 9x9 maze grid.

## Folder Structure
- `data/`: Kannada-MNIST and Dig-MNIST `.npz` files.
- `src/run.py`: Single entry point for ML/DL training, PCA analysis, test + Dig-MNIST evaluation, plots, and RL.
- `src/demo.py`: Interactive Tkinter drawing demo (`python src/run.py --demo`).
- `src/rl_maze.py`: Simulated 9x9 maze environment and Q-learning / SARSA trainer.
- `models/`: Saved PCA transformer, KNN models, ANN checkpoints, and `cnn_model.pt`.
- `results/`: Metrics CSVs, plots, checkpoints, and `run_log.jsonl`.
- `report.md`: Simple-word project report.
- `viva_notes.md`: 15 viva questions and answers.

## How to Run
Train and evaluate all models + RL:
```bash
python src/run.py
```
Launch the interactive drawing window (after training):
```bash
python src/run.py --demo
```
