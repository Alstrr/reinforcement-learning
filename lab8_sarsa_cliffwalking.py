# Лабораторная №8. Сравнение Q-learning и SARSA в Gymnasium.
# Установка: pip install gymnasium==1.4.0 numpy matplotlib
from pathlib import Path
import json
import csv

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ALPHA, GAMMA, EPSILON = 0.1, 1.0, 0.1
EPISODES, LIMIT = 1000, 1000
SEEDS = tuple(range(20261109, 20261129))
NAMES = ("Q-learning", "SARSA")
ARROWS = ("^", ">", "v", "<")


def choose(q, state, rng, eps=EPSILON):
    if rng.random() < eps:
        return int(rng.integers(4))
    row = q[state]
    return int(rng.choice(np.flatnonzero(row == row.max())))


def update(q, s, a, r, nxt, done, method, a_next=None):
    future = 0.0
    if not done:
        future = q[nxt].max() if method == "Q-learning" else q[nxt, a_next]
    q[s, a] += ALPHA * (r + GAMMA * future - q[s, a])


def train(method, seed):
    env = gym.make("CliffWalking-v1", is_slippery=False,
                   max_episode_steps=LIMIT)
    rng = np.random.default_rng(seed)
    q = np.zeros((48, 4))
    returns = np.zeros(EPISODES)
    falls = np.zeros(EPISODES, dtype=int)
    cutoffs = np.zeros(EPISODES, dtype=int)
    state, _ = env.reset(seed=seed)
    for episode in range(EPISODES):
        if episode:
            state, _ = env.reset()
        action = choose(q, state, rng) if method == "SARSA" else None
        while True:
            if method == "Q-learning":
                action = choose(q, state, rng)
            nxt, reward, terminated, truncated, _ = env.step(action)
            # На искусственном лимите bootstrap сохраняется.
            nxt_action = (
                choose(q, nxt, rng)
                if method == "SARSA" and not terminated else None
            )
            update(q, state, action, reward, nxt, terminated, method, nxt_action)
            returns[episode] += reward
            falls[episode] += int(reward == -100)
            state, action = nxt, nxt_action
            if terminated or truncated:
                cutoffs[episode] = int(truncated)
                break
    env.close()
    assert np.isfinite(q).all() and np.all(q <= 0)
    return q, returns, falls, cutoffs


def evaluate(q, eps=0.0, episodes=1, seed=90261109):
    env = gym.make("CliffWalking-v1", is_slippery=False,
                   max_episode_steps=LIMIT)
    rng = np.random.default_rng(seed)
    totals, falls, lengths, successes, paths = [], [], [], [], []
    state, _ = env.reset(seed=seed)
    for episode in range(episodes):
        if episode:
            state, _ = env.reset()
        path, total, fallen = [state], 0.0, 0
        while True:
            action = int(q[state].argmax()) if eps == 0 else choose(q, state, rng, eps)
            state, reward, terminated, truncated, _ = env.step(action)
            path.append(state)
            total += reward
            fallen += int(reward == -100)
            if terminated or truncated:
                break
        totals.append(total)
        falls.append(fallen)
        lengths.append(len(path) - 1)
        successes.append(terminated)
        paths.append(path)
    env.close()
    return {
        "return": float(np.mean(totals)), "falls": float(np.mean(falls)),
        "length": float(np.mean(lengths)), "success": float(np.mean(successes)),
        "path": paths[0],
    }


def grid(ax, title):
    for row in range(4):
        for col in range(12):
            color = "#f5f7f8"
            if row == 3:
                color = "#c8e4ce" if col in (0, 11) else "#4b5563"
            ax.add_patch(Rectangle((col - .5, row - .5), 1, 1,
                                   facecolor=color, edgecolor="white"))
    ax.text(0, 3, "S", ha="center", va="center")
    ax.text(11, 3, "G", ha="center", va="center")
    ax.text(5.5, 3, "ОБРЫВ", ha="center", va="center", color="white")
    ax.set(xlim=(-.5, 11.5), ylim=(3.5, -.5), title=title,
           xticks=range(12), yticks=range(4))
    ax.set_aspect("equal")


def main(output_dir=None):
    base = (Path(__file__).resolve().parent
            if "__file__" in globals() else Path.cwd())
    out = Path(output_dir) if output_dir else base / "results"
    out.mkdir(parents=True, exist_ok=True)
    data, examples, summary, tables = {}, {}, [], {}
    for method in NAMES:
        records = [train(method, seed) for seed in SEEDS]
        reward = np.stack([r[1] for r in records])
        falls = np.stack([r[2] for r in records])
        greedy = [evaluate(r[0]) for r in records]
        exploratory = [evaluate(r[0], EPSILON, 200, seed + 50000)
                       for r, seed in zip(records, SEEDS)]
        data[method] = reward
        tables[method] = np.stack([r[0] for r in records])
        examples[method] = greedy[0]
        tail = reward[:, -100:].mean(axis=1)
        row = {
            "method": method, "train_last100": float(tail.mean()),
            "train_last100_sd": float(tail.std(ddof=1)),
            "train_falls_last100": float(falls[:, -100:].mean()),
            "greedy_return": float(np.mean([r['return'] for r in greedy])),
            "greedy_success": float(np.mean([r['success'] for r in greedy])),
            "greedy_length": float(np.mean([r['length'] for r in greedy])),
            "exploratory_return": float(np.mean([r['return'] for r in exploratory])),
            "exploratory_falls": float(np.mean([r['falls'] for r in exploratory])),
            "cutoffs": int(sum(r[3].sum() for r in records)),
        }
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        print("First-seed greedy path:", examples[method]['path'], flush=True)
    window = 20
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for method, returns in data.items():
        smooth = np.stack([np.convolve(r, np.ones(window) / window,
                                      mode="valid") for r in returns])
        mean = smooth.mean(axis=0)
        se = smooth.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
        x = np.arange(window, EPISODES + 1)
        ax.plot(x, mean, label=method)
        ax.fill_between(x, mean - se, mean + se, alpha=.15)
    ax.set(xlabel="Эпизоды обучения", ylabel="Награда за эпизод")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out / "learning.png", dpi=180)
    plt.close(fig)
    for kind in ("trajectories", "policies", "values"):
        fig, axes = plt.subplots(2, 1, figsize=(9, 6.7), layout="constrained")
        for ax, method in zip(axes, NAMES):
            q = tables[method][0]
            grid(ax, method)
            if kind == "trajectories":
                path = examples[method]['path']
                ax.plot(np.array(path) % 12, np.array(path) // 12,
                        "o-", color="#176b9b", ms=4, lw=2)
            elif kind == "policies":
                for s in range(36):
                    ax.text(s % 12, s // 12, ARROWS[q[s].argmax()],
                            ha="center", va="center", fontsize=14)
            else:
                values = q.max(axis=1).reshape(4, 12).copy()
                values[3, :] = np.nan
                im = ax.imshow(values, cmap="viridis", vmin=-35, vmax=0, zorder=2)
                for s in range(36):
                    ax.text(s % 12, s // 12, f"{values.flat[s]:.0f}",
                            ha="center", va="center", color="white", fontsize=8, zorder=3)
        if kind == "values":
            fig.colorbar(im, ax=axes, label="max Q(s,a), общая шкала")
        fig.savefig(out / (kind + ".png"), dpi=180)
        plt.close(fig)
    metadata = {
        "alpha": ALPHA, "gamma": GAMMA, "epsilon": EPSILON,
        "episodes": EPISODES, "seeds": SEEDS, "limit": LIMIT,
        "gymnasium": gym.__version__, "numpy": np.__version__,
        "summary": summary, "example_seed": SEEDS[0], "examples": examples,
    }
    (out / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    np.savez_compressed(out / "experiments.npz",
                        q_learning=tables[NAMES[0]], sarsa=tables[NAMES[1]],
                        reward_q=data[NAMES[0]], reward_sarsa=data[NAMES[1]])
    print("Results:", out)


if __name__ == "__main__":
    main()
