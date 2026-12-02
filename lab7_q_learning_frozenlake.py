# Лабораторная № 7. Q-learning в настоящей среде Gymnasium FrozenLake-v1.
# Установка: pip install gymnasium==1.4.0 numpy matplotlib
from pathlib import Path
import csv
import json

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


EPISODES = 6000
INTERVAL = 500
SEEDS = tuple(range(20261022, 20261030))
CONFIGS = (
    ("base", 0.1, 0.99, "decay"),
    ("alpha_003", 0.03, 0.99, "decay"),
    ("alpha_05", 0.5, 0.99, "decay"),
    ("gamma_05", 0.1, 0.5, "decay"),
    ("gamma_09", 0.1, 0.9, "decay"),
    ("eps_const", 0.1, 0.99, "constant"),
    ("eps_fast", 0.1, 0.99, "fast"),
)
ARROWS = np.array(["<", "v", ">", "^"])


def epsilon(episode, mode):
    if mode == "constant":
        return 0.1
    scale = 180.0 if mode == "fast" else 1800.0
    return max(0.05, float(np.exp(-episode / scale)))


class QLearningAgent:
    def __init__(self, alpha, gamma, seed):
        self.q = np.zeros((16, 4))
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def action(self, state, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(4))
        row = self.q[state]
        # При равных оценках не отдаём предпочтение левому действию.
        choices = np.flatnonzero(row == row.max())
        return int(self.rng.choice(choices))

    def update(self, state, action, reward, next_state, terminated):
        future = 0.0 if terminated else self.q[next_state].max()
        target = reward + self.gamma * future
        self.q[state, action] += self.alpha * (
            target - self.q[state, action]
        )


def policy_success(model, policy, horizon=100):
    # Точная оценка вероятности цели за <=100 шагов, только для анализа.
    # Модель переходов НЕ используется при обучении агента.
    transition = np.zeros((16, 16))
    immediate = np.zeros(16)
    for state in range(16):
        for prob, nxt, reward, done in model[state][int(policy[state])]:
            immediate[state] += prob * reward
            if not done:
                transition[state, nxt] += prob
    values = np.zeros(16)
    for _ in range(horizon):
        values = immediate + transition @ values
    return float(values[0])


def train(config, seed):
    name, alpha, gamma, mode = config
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
    agent = QLearningAgent(alpha, gamma, seed + 100000)
    checkpoints = [policy_success(env.unwrapped.P, agent.q.argmax(axis=1))]
    rewards = np.zeros(EPISODES)
    steps_total = 0
    state, _ = env.reset(seed=seed)
    for episode in range(EPISODES):
        if episode:
            state, _ = env.reset()
        eps = epsilon(episode, mode)
        while True:
            action = agent.action(state, eps)
            nxt, reward, terminated, truncated, _ = env.step(action)
            # При TimeLimit сохраняем bootstrap; на цели/яме — нет.
            agent.update(state, action, reward, nxt, terminated)
            steps_total += 1
            rewards[episode] += reward
            state = nxt
            if terminated or truncated:
                break
        if (episode + 1) % INTERVAL == 0:
            checkpoints.append(policy_success(
                env.unwrapped.P, agent.q.argmax(axis=1)
            ))
    env.close()
    assert np.isfinite(agent.q).all()
    assert np.all((agent.q >= 0) & (agent.q <= 1 + 1e-10))
    return np.array(checkpoints), rewards, agent.q, steps_total


def rollout(q, episodes=2000):
    # Отдельные эпизоды, без обучения и без epsilon-исследования.
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
    wins = 0
    state, _ = env.reset(seed=90261022)
    for episode in range(episodes):
        if episode:
            state, _ = env.reset()
        while True:
            action = int(q[state].argmax())
            state, reward, done, cutoff, _ = env.step(action)
            wins += int(reward)
            if done or cutoff:
                break
    env.close()
    return wins / episodes


def main(output_dir=None):
    base = (
        Path(__file__).resolve().parent
        if "__file__" in globals() else Path.cwd()
    )
    out = Path(output_dir) if output_dir else base / "results"
    out.mkdir(parents=True, exist_ok=True)
    curves, summary, tables = {}, [], {}
    for config in CONFIGS:
        records = [train(config, seed) for seed in SEEDS]
        name, alpha, gamma, mode = config
        values = np.stack([r[0] for r in records])
        curves[name] = values
        tables[name] = records[0][2]
        # Операционное определение достижения уровня, не доказательство сходимости.
        mean_curve = values.mean(axis=0)
        reached = [
            i * INTERVAL for i in range(1, len(mean_curve) - 2)
            if np.all(mean_curve[i:i + 3] >= 0.6)
        ]
        row = {
            "name": name, "alpha": alpha, "gamma": gamma, "epsilon": mode,
            "final_success": float(values[:, -1].mean()),
            "final_sd": float(values[:, -1].std(ddof=1)),
            "last3_success": float(values[:, -3:].mean()),
            "episodes_to_60": reached[0] if reached else None,
            "train_last500": float(np.mean([r[1][-500:].mean() for r in records])),
            "mean_steps": float(np.mean([r[3] for r in records])),
        }
        summary.append(row)
        print(
            f"{name}: final={row['final_success']:.3f}, "
            f"sd={row['final_sd']:.3f}, "
            f"last3={row['last3_success']:.3f}, "
            f"episodes_to_60={row['episodes_to_60']}", flush=True
        )
    x = np.arange(0, EPISODES + 1, INTERVAL)
    for filename, names, title in (
        ("alpha.png", ("alpha_003", "base", "alpha_05"), "Влияние alpha"),
        ("gamma.png", ("gamma_05", "gamma_09", "base"), "Влияние gamma"),
        ("epsilon.png", ("eps_const", "base", "eps_fast"), "Исследование epsilon"),
    ):
        fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
        for name in names:
            values = curves[name]
            mean = values.mean(axis=0)
            se = values.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
            ax.plot(x, mean, marker="o", ms=3, label=name)
            ax.fill_between(x, np.maximum(0, mean - se),
                            np.minimum(1, mean + se), alpha=0.15)
        ax.axhline(0.6, color="gray", ls="--", lw=1)
        ax.set(xlabel="Эпизоды обучения", ylabel="Вероятность успеха",
               ylim=(0, 1), title=title)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)
    q = tables["base"]
    np.savetxt(out / "q_table.csv", q, delimiter=",", fmt="%.8f")
    policy = ARROWS[q.argmax(axis=1)].reshape(4, 4)
    map_rows = ("SFFF", "FHFH", "FFFH", "HFFG")
    for i, row in enumerate(map_rows):
        for j, cell in enumerate(row):
            if cell in "HG":
                policy[i, j] = cell
    empirical = rollout(q)
    exact = float(curves["base"][0, -1])
    metadata = {
        "episodes": EPISODES, "seeds": SEEDS, "interval": INTERVAL,
        "gymnasium": gym.__version__, "numpy": np.__version__,
        "is_slippery": True, "time_limit": 100,
        "summary": summary, "base_policy_seed": SEEDS[0],
        "base_policy": policy.tolist(), "base_exact_success": exact,
        "base_rollout_success": empirical, "rollout_episodes": 2000,
    }
    (out / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    np.savez_compressed(out / "learning_curves.npz", **curves)
    print("Base policy (first seed, not selected for best result):")
    print("\n".join(" ".join(row) for row in policy))
    print(f"Exact success={exact:.4f}; 2000 rollouts={empirical:.4f}")
    print("Results:", out)


if __name__ == "__main__":
    main()
