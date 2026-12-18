"""Simulated 2D maze solver for RL (Q-learning vs SARSA).

NOTE: This grid maze is a discrete simulation environment used to compare
Q-learning and SARSA across 5 random seeds.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right


class MazeGrid:
    """9x9 simulated maze with walls, start (0,0), and exit (8,8)."""

    def __init__(self) -> None:
        self.layout = np.array([
            [0, 0, 1, 0, 0, 0, 1, 0, 0],
            [1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 1, 1, 0, 1, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0],
        ], dtype=np.int32)
        self.rows, self.cols = self.layout.shape
        self.start = (0, 0)
        self.goal = (8, 8)
        self.state = self.start

    def reset(self) -> tuple[int, int]:
        self.state = self.start
        return self.state

    def step(self, action: int) -> tuple[tuple[int, int], float, bool]:
        dr, dc = ACTIONS[action]
        r, c = self.state
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or self.layout[nr, nc] == 1:
            return self.state, -5.0, False
        self.state = (nr, nc)
        if self.state == self.goal:
            return self.state, 50.0, True
        return self.state, -1.0, False


def _choose(q: np.ndarray, s: tuple[int, int], eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(0, len(ACTIONS)))
    vals = q[s[0], s[1]]
    best = np.flatnonzero(vals == vals.max())
    return int(rng.choice(best))


def train_tabular(
    algo: str,
    seed: int,
    episodes: int = 600,
    alpha: float = 0.2,
    gamma: float = 0.95,
    max_steps: int = 150,
) -> tuple[np.ndarray, list[float], list[bool]]:
    rng = np.random.default_rng(seed)
    env = MazeGrid()
    q = np.zeros((env.rows, env.cols, len(ACTIONS)), dtype=np.float64)
    rewards: list[float] = []
    solved: list[bool] = []

    for ep in range(episodes):
        eps = max(0.05, 1.0 - 0.95 * (ep / max(1, int(episodes * 0.75))))
        s = env.reset()
        a = _choose(q, s, eps, rng) if algo != "q_learning" else 0
        ep_reward = 0.0
        done_goal = False

        for _ in range(max_steps):
            if algo == "q_learning":
                a = _choose(q, s, eps, rng)
            ns, r, done = env.step(a)
            ep_reward += r
            if algo == "q_learning":
                target = r if done else r + gamma * float(np.max(q[ns[0], ns[1]]))
                q[s[0], s[1], a] += alpha * (target - q[s[0], s[1], a])
                s = ns
            else:
                na = _choose(q, ns, eps, rng) if not done else 0
                target = r if done else r + gamma * float(q[ns[0], ns[1], na])
                q[s[0], s[1], a] += alpha * (target - q[s[0], s[1], a])
                s, a = ns, na
            if done:
                done_goal = True
                break
        rewards.append(ep_reward)
        solved.append(done_goal)

    return q, rewards, solved


def _rollout_greedy(env: MazeGrid, q: np.ndarray, max_steps: int = 80) -> tuple[list[tuple[int, int]], bool]:
    s = env.reset()
    path = [s]
    visited = {s}
    for _ in range(max_steps):
        a = int(np.argmax(q[s[0], s[1]]))
        ns, _, done = env.step(a)
        if not done and ns in visited:
            return path, False
        path.append(ns)
        if done:
            return path, True
        visited.add(ns)
        s = ns
    return path, False


def run_rl_experiment(results_dir: Path, seeds: tuple[int, ...] = (42, 101, 202, 303, 404)) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    episodes = 600
    summary: dict[str, dict] = {
        "note": "Simulated 9x9 maze grid environment (not physical robot hardware).",
        "seeds": list(seeds),
        "episodes": episodes,
    }
    curves: dict[str, np.ndarray] = {}
    last_q: dict[str, np.ndarray] = {}

    for algo in ("q_learning", "sarsa"):
        all_r, all_s = [], []
        for s in seeds:
            q, rew, sol = train_tabular(algo, seed=s, episodes=episodes)
            all_r.append(rew)
            all_s.append(sol)
            last_q[algo] = q
        mat = np.asarray(all_r, dtype=np.float64)
        s_mat = np.asarray(all_s, dtype=np.float64)
        curves[algo] = mat
        summary[algo] = {
            "mean_reward_last_100": round(float(mat[:, -100:].mean()), 3),
            "std_reward_last_100": round(float(mat[:, -100:].mean(axis=1).std()), 3),
            "solve_rate_last_100": round(float(s_mat[:, -100:].mean()), 4),
        }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    kernel = np.ones(20) / 20
    for algo, label, color in [("q_learning", "Q-learning", "#1f77b4"), ("sarsa", "SARSA", "#d62728")]:
        sm = np.array([np.convolve(row, kernel, mode="valid") for row in curves[algo]])
        x = np.arange(sm.shape[1]) + 20
        mean, std = sm.mean(axis=0), sm.std(axis=0)
        ax.plot(x, mean, label=label, color=color, linewidth=2)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)
    ax.set_title("Simulated Maze Solver: Q-learning vs SARSA (5 Seeds)")
    ax.set_xlabel("Episode (20-episode moving average)")
    ax.set_ylabel("Reward per Episode")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_reward_per_episode.png", dpi=150)
    plt.close(fig)

    env = MazeGrid()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
    for ax, (algo, title) in zip(axes, [("q_learning", "Q-learning Path"), ("sarsa", "SARSA Path")]):
        ax.imshow(env.layout, cmap="Greys", vmin=0, vmax=1)
        path, _ = _rollout_greedy(env, last_q[algo])
        ys = [p[0] for p in path]
        xs = [p[1] for p in path]
        ax.plot(xs, ys, marker="o", color="#2ca02c", linewidth=2, markersize=4)
        ax.scatter([env.start[1]], [env.start[0]], color="blue", s=70, label="Start")
        ax.scatter([env.goal[1]], [env.goal[0]], color="gold", s=90, marker="*", label="Goal")
        ax.set_title(f"{title} (Simulation, len={len(path)-1})")
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "rl_maze_paths.png", dpi=150)
    plt.close(fig)

    (results_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rl_experiment(Path(__file__).resolve().parent.parent / "results"), indent=2))
