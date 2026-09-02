import argparse
import datetime
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from policy import ActorCriticNet


DATE_FORMAT = "%m-%d %H:%M:%S"
BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

# The environments and networks are small, so one CPU thread is enough.
torch.set_num_threads(1)


class RunningMeanStd:
    """Keep online mean and variance for observation normalization."""

    def __init__(self, obs_dim: int):
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.var = np.ones(obs_dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, observations: Sequence[float]):
        batch = np.asarray(observations, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None, :]
        if batch.ndim != 2:
            raise ValueError("observations must be (obs_dim,) or (batch, obs_dim)")

        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean += delta * batch_count / total_count

        mean_a = self.var * self.count
        mean_b = batch_var * batch_count
        correction = delta**2 * self.count * batch_count / total_count
        self.var = np.maximum(
            (mean_a + mean_b + correction) / total_count,
            1e-6,
        )
        self.count = total_count

    def normalize(self, observations: Sequence[float]) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        return (observations - self.mean) / np.sqrt(self.var + 1e-8)

    def state_dict(self) -> Dict[str, object]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: Dict[str, object]):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    next_values: Sequence[float],
    bootstrap_masks: Sequence[float],
    gae_masks: Sequence[float],
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and the corresponding value targets."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    bootstrap_masks = np.asarray(bootstrap_masks, dtype=np.float32)
    gae_masks = np.asarray(gae_masks, dtype=np.float32)

    advantages = np.zeros_like(rewards)
    gae = 0.0
    for step in reversed(range(len(rewards))):
        delta = (
            rewards[step]
            + gamma * next_values[step] * bootstrap_masks[step]
            - values[step]
        )
        gae = delta + gamma * gae_lambda * gae_masks[step] * gae
        advantages[step] = gae

    return values + advantages, advantages


class Agent:
    """A compact single-environment PPO implementation."""

    def __init__(
        self,
        env_id: str = "CartPole-v1",
        hidden_dim: int = 128,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        lr: float = 2.5e-4,
        critic_lr: float = 1e-3,
        clip_epsilon: float = 0.2,
        update_epochs: int = 10,
        minibatch_size: int = 64,
        rollout_steps: int = 2048,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        value_clip_range: Optional[float] = None,
        max_grad_norm: float = 0.5,
        normalize_observations: bool = True,
        lr_decay_steps: int = 1_000_000,
        min_lr_ratio: float = 0.1,
        seed: Optional[int] = 42,
    ):
        self.env_id = env_id
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.rollout_steps = rollout_steps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.value_clip_range = value_clip_range
        self.max_grad_norm = max_grad_norm
        self.normalize_observations = normalize_observations
        self.lr_decay_steps = max(0, lr_decay_steps)
        self.min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)
        self.seed = seed

        self._set_seed(seed)
        self.env = gym.make(env_id)
        self.obs_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n
        self.obs_rms = RunningMeanStd(self.obs_dim)

        if seed is not None:
            self.env.action_space.seed(seed)

        self.policy = ActorCriticNet(
            self.obs_dim,
            self.action_dim,
            hidden_dim=hidden_dim,
        ).to(DEVICE)
        self.optimizer = optim.Adam(
            [
                {
                    "params": self.policy.actor.parameters(),
                    "lr": lr,
                    "initial_lr": lr,
                },
                {
                    "params": self.policy.critic.parameters(),
                    "lr": critic_lr,
                    "initial_lr": critic_lr,
                },
            ],
            eps=1e-5,
        )

        self.env_name = env_id.replace("/", "_")
        self.checkpoint_dir = BASE_DIR / "checkpoints" / self.env_name
        self.plot_dir = BASE_DIR / "plots" / self.env_name
        self.log_file = BASE_DIR / f"PPO_{self.env_name}.log"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.plot_dir.mkdir(parents=True, exist_ok=True)

        self.episode_count = 0
        self.episode_reward = 0.0

    @staticmethod
    def _set_seed(seed: Optional[int]):
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def train(
        self,
        target_reward: float = 475.0,
        max_episodes: int = 20000,
        plot_interval: int = 10,
    ) -> Dict[str, object]:
        """Train until the recent-100 reward reaches the target."""
        print(f"开始训练 PPO（目标平均奖励: {target_reward}）...")
        self._init_log()
        self.policy.train()

        observation, _ = self.env.reset(seed=self.seed)
        self.episode_count = 0
        self.episode_reward = 0.0

        episode_rewards: List[float] = []
        avg_rewards: List[float] = []
        best_avg = -float("inf")
        current_avg = -float("inf")
        total_steps = 0
        update_count = 0
        solved_episode: Optional[int] = None

        while len(episode_rewards) < max_episodes:
            rollout = self._collect_rollout(
                observation,
                max_episodes - len(episode_rewards),
            )
            observation = rollout["next_observation"]
            episode_rewards.extend(rollout["episode_rewards"])
            total_steps += int(rollout["steps"])

            if not rollout["observations"]:
                break

            update_count += 1
            batch = self._prepare_batch(rollout)
            metrics = self._update_policy(batch, total_steps)

            for episode_reward in rollout["episode_rewards"]:
                episode_index = len(avg_rewards)
                last_100 = episode_rewards[
                    max(0, episode_index - 99) : episode_index + 1
                ]
                current_avg = float(np.mean(last_100))
                avg_rewards.append(current_avg)

                # A best checkpoint must use a complete 100-episode window.
                if len(last_100) == 100 and current_avg > best_avg:
                    best_avg = current_avg
                    self._save_model(
                        episode=episode_index + 1,
                        avg_reward=current_avg,
                        best=True,
                    )

                if len(last_100) == 100 and current_avg >= target_reward:
                    solved_episode = episode_index + 1
                    break

            if update_count == 1 or update_count % plot_interval == 0:
                episode = len(episode_rewards)
                self._log_training(
                    episode=episode,
                    total_steps=total_steps,
                    avg_reward=current_avg,
                    metrics=metrics,
                )
                print(
                    f"{datetime.datetime.now().strftime(DATE_FORMAT)}: "
                    f"Update {update_count:4d} | Episode {episode:5d} | "
                    f"近100轮均值: {current_avg:7.1f} | "
                    f"Actor Loss: {metrics['actor_loss']:8.4f} | "
                    f"Critic Loss: {metrics['critic_loss']:8.4f} | "
                    f"Entropy: {metrics['entropy']:6.3f}"
                )
                self._plot_reward(episode_rewards, avg_rewards)

            if solved_episode is not None:
                print(
                    f"\n达到目标平均奖励 {target_reward}！"
                    f"\avg-100={current_avg}！"
                    f"在 Episode {solved_episode} 提前结束！"
                )
                break

        self._plot_reward(episode_rewards, avg_rewards)
        if episode_rewards:
            self._save_model(
                episode=len(episode_rewards),
                avg_reward=current_avg,
                best=False,
            )
        print("\n训练全部结束！")

        return {
            "episodes": len(episode_rewards),
            "total_steps": total_steps,
            "episode_rewards": episode_rewards,
            "avg_rewards": avg_rewards,
            "best_100_avg": best_avg,
        }

    def _collect_rollout(
        self,
        observation: Sequence[float],
        max_episodes: int,
    ) -> Dict[str, object]:
        """Collect one fixed-length on-policy rollout."""
        observations: List[np.ndarray] = []
        actions: List[int] = []
        log_probs: List[float] = []
        values: List[float] = []
        next_values: List[float] = []
        rewards: List[float] = []
        bootstrap_masks: List[float] = []
        gae_masks: List[float] = []
        episode_rewards: List[float] = []

        for _ in range(self.rollout_steps):
            if len(episode_rewards) >= max_episodes:
                break

            obs_tensor = self._obs_tensor(observation, update=True)
            with torch.no_grad():
                action, log_prob, _, value = self.policy.sample_action(obs_tensor)

            next_observation, reward, terminated, truncated, _ = self.env.step(
                action
            )
            done = terminated or truncated

            if terminated:
                next_value = 0.0
                bootstrap_mask = 0.0
            else:
                next_tensor = self._obs_tensor(next_observation, update=False)
                with torch.no_grad():
                    next_value = float(self.policy.get_value(next_tensor).item())
                bootstrap_mask = 1.0

            observations.append(obs_tensor.cpu().numpy())
            actions.append(action)
            log_probs.append(float(log_prob.item()))
            values.append(float(value.item()))
            next_values.append(next_value)
            rewards.append(float(reward))
            bootstrap_masks.append(bootstrap_mask)
            # Do not connect GAE across either type of episode boundary.
            gae_masks.append(0.0 if done else 1.0)

            self.episode_reward += float(reward)
            if done:
                episode_rewards.append(self.episode_reward)
                self.episode_reward = 0.0
                self.episode_count += 1
                reset_seed = (
                    None
                    if self.seed is None
                    else self.seed + self.episode_count
                )
                observation, _ = self.env.reset(seed=reset_seed)
            else:
                observation = next_observation

        returns, advantages = self._compute_gae(
            rewards,
            values,
            next_values,
            bootstrap_masks,
            gae_masks,
        )
        return {
            "observations": observations,
            "actions": actions,
            "log_probs": log_probs,
            "values": values,
            "returns": returns,
            "advantages": advantages,
            "episode_rewards": episode_rewards,
            "steps": len(observations),
            "next_observation": observation,
        }

    def _compute_gae(
        self,
        rewards: Sequence[float],
        values: Sequence[float],
        next_values: Sequence[float],
        bootstrap_masks: Sequence[float],
        gae_masks: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        return compute_gae(
            rewards,
            values,
            next_values,
            bootstrap_masks,
            gae_masks,
            self.gamma,
            self.gae_lambda,
        )

    def _prepare_batch(self, rollout: Dict[str, object]) -> Dict[str, torch.Tensor]:
        advantages = torch.as_tensor(
            rollout["advantages"], dtype=torch.float32, device=DEVICE
        )
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        return {
            "observations": torch.as_tensor(
                np.asarray(rollout["observations"]),
                dtype=torch.float32,
                device=DEVICE,
            ),
            "actions": torch.as_tensor(
                rollout["actions"], dtype=torch.long, device=DEVICE
            ),
            "old_log_probs": torch.as_tensor(
                rollout["log_probs"], dtype=torch.float32, device=DEVICE
            ),
            "old_values": torch.as_tensor(
                rollout["values"], dtype=torch.float32, device=DEVICE
            ),
            "returns": torch.as_tensor(
                rollout["returns"], dtype=torch.float32, device=DEVICE
            ),
            "advantages": advantages,
        }

    def _update_policy(
        self,
        batch: Dict[str, torch.Tensor],
        total_steps: int = 0,
    ) -> Dict[str, float]:
        """Run several PPO epochs over one rollout."""
        self._update_learning_rate(total_steps)
        batch_size = batch["observations"].shape[0]
        minibatch_size = min(self.minibatch_size, batch_size)
        metrics = {"actor_loss": [], "critic_loss": [], "entropy": []}

        for _ in range(self.update_epochs):
            indices = torch.randperm(batch_size, device=DEVICE)
            for start in range(0, batch_size, minibatch_size):
                minibatch = indices[start : start + minibatch_size]
                log_probs, entropy, values = self.policy.evaluate_actions(
                    batch["observations"][minibatch],
                    batch["actions"][minibatch],
                )

                ratios = torch.exp(
                    log_probs - batch["old_log_probs"][minibatch]
                )
                advantages = batch["advantages"][minibatch]
                unclipped = ratios * advantages
                clipped = torch.clamp(
                    ratios,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * advantages
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                actor_loss -= self.entropy_coef * entropy.mean()

                value_loss = self._value_loss(
                    values,
                    batch["old_values"][minibatch],
                    batch["returns"][minibatch],
                )
                critic_loss = self.value_coef * 0.5 * value_loss

                self.optimizer.zero_grad()
                (actor_loss + critic_loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(), self.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    self.policy.critic.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                metrics["actor_loss"].append(float(actor_loss.item()))
                metrics["critic_loss"].append(float(critic_loss.item()))
                metrics["entropy"].append(float(entropy.mean().item()))

        return {key: float(np.mean(value)) for key, value in metrics.items()}

    def _update_learning_rate(self, total_steps: int):
        """Linearly decay both learning rates while keeping a small floor."""
        if self.lr_decay_steps == 0:
            return

        progress = 1.0 - min(total_steps / self.lr_decay_steps, 1.0)
        scale = max(progress, self.min_lr_ratio)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * scale

    def _value_loss(
        self,
        values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Use PPO's clipped value objective when clipping is enabled."""
        unclipped_loss = F.mse_loss(values, returns, reduction="none")
        if self.value_clip_range is None:
            return unclipped_loss.mean()

        clipped_values = old_values + torch.clamp(
            values - old_values,
            -self.value_clip_range,
            self.value_clip_range,
        )
        clipped_loss = F.mse_loss(clipped_values, returns, reduction="none")
        return torch.maximum(unclipped_loss, clipped_loss).mean()

    def _obs_tensor(
        self, observation: Sequence[float], update: bool
    ) -> torch.Tensor:
        if self.normalize_observations and update:
            self.obs_rms.update(observation)
        if self.normalize_observations:
            observation = self.obs_rms.normalize(observation)
        return torch.as_tensor(observation, dtype=torch.float32, device=DEVICE)

    def evaluate(self, num_episodes: int = 5, render: bool = False) -> List[float]:
        """Evaluate the policy greedily."""
        eval_env = gym.make(
            self.env_id,
            render_mode="human" if render else None,
        )
        rewards: List[float] = []
        self.policy.eval()
        print(f"\n开始策略评估 ({num_episodes} 轮)...")

        try:
            for episode in range(num_episodes):
                eval_seed = (
                    None
                    if self.seed is None
                    else self.seed + 10000 + episode
                )
                observation, _ = eval_env.reset(seed=eval_seed)
                episode_reward = 0.0
                done = False

                while not done:
                    obs_tensor = self._obs_tensor(observation, update=False)
                    action = self.policy.get_action(obs_tensor)
                    observation, reward, terminated, truncated, _ = eval_env.step(
                        action
                    )
                    episode_reward += float(reward)
                    done = terminated or truncated

                rewards.append(episode_reward)
                print(
                    f"评估轮次 {episode + 1:2d} | 总得分: {episode_reward:7.1f}"
                )
        finally:
            eval_env.close()
            self.policy.train()

        if rewards:
            print(f"评估平均奖励: {np.mean(rewards):.2f}")
        return rewards

    def load_model(self, model_path: Optional[str] = None) -> bool:
        """Load model parameters and observation statistics from a checkpoint."""
        path = self._resolve_checkpoint(model_path, self.env_id)
        if not path.exists():
            print(f"模型文件不存在: {path}")
            return False

        try:
            checkpoint = torch.load(
                path,
                map_location=DEVICE,
                weights_only=False,
            )
            self.policy.load_state_dict(checkpoint["model_state_dict"])
            if "obs_rms" in checkpoint:
                self.obs_rms.load_state_dict(checkpoint["obs_rms"])
            print(f"成功加载模型: {path.name} avg-100: {checkpoint["avg_reward"]}")
            return True
        except (KeyError, RuntimeError, OSError) as error:
            print(f"加载模型失败: {error}")
            return False

    @staticmethod
    def _resolve_checkpoint(
        model_path: Optional[str], env_id: str
    ) -> Path:
        if model_path is None:
            env_name = env_id.replace("/", "_")
            return BASE_DIR / "checkpoints" / env_name / "best_policy.pth"

        path = Path(model_path)
        if path.is_absolute() or path.exists():
            return path
        return BASE_DIR / path

    def _save_model(self, episode: int, avg_reward: float, best: bool):
        filename = "best_policy.pth" if best else f"final_policy_ep{episode}.pth"
        torch.save(
            {
                "episode": episode,
                "avg_reward": avg_reward,
                "env_id": self.env_id,
                "model_state_dict": self.policy.state_dict(),
                "obs_rms": self.obs_rms.state_dict(),
            },
            self.checkpoint_dir / filename,
        )

    def _plot_reward(
        self,
        episode_rewards: Sequence[float],
        avg_rewards: Sequence[float],
    ):
        plt.figure(figsize=(10, 5))
        plt.plot(
            episode_rewards,
            alpha=0.3,
            color="steelblue",
            label="Episode Reward",
        )
        if avg_rewards:
            plt.plot(
                np.arange(1, len(avg_rewards) + 1),
                avg_rewards,
                color="firebrick",
                linewidth=2.0,
                label="100-Episode Moving Avg",
            )
        plt.title(f"PPO Training - {self.env_id}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="upper left")
        plt.savefig(
            self.plot_dir / "training_curve.png",
            dpi=120,
            bbox_inches="tight",
        )
        plt.close()

    def _init_log(self):
        self.log_file.write_text(
            f"\n{'=' * 20} 训练启动: "
            f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"{'=' * 20}\n",
            encoding="utf-8",
        )

    def _log_training(
        self,
        episode: int,
        total_steps: int,
        avg_reward: float,
        metrics: Dict[str, float],
    ):
        message = (
            f"{datetime.datetime.now().strftime(DATE_FORMAT)}: "
            f"Episode {episode:5d} | Steps: {total_steps:7d} | "
            f"100-Avg: {avg_reward:7.1f} | "
            f"Actor Loss: {metrics['actor_loss']:8.4f} | "
            f"Critic Loss: {metrics['critic_loss']:8.4f} | "
            f"Entropy: {metrics['entropy']:6.3f}\n"
        )
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(message)

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate PPO.")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--train", action="store_true", help="开始训练")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--target-reward", type=float, default=None)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument(
        "--value-clip-range",
        type=float,
        default=0.0,
        help="value clipping 范围；0 表示关闭",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--no-obs-normalization", action="store_true")
    parser.add_argument("--lr-decay-steps", type=int, default=1_000_000)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-interval", type=int, default=10)
    args = parser.parse_args()

    seed = None if args.seed < 0 else args.seed
    target_reward = args.target_reward
    if target_reward is None:
        target_reward = 270.0 if "LunarLander" in args.env_id else 475.0

    value_clip_range = args.value_clip_range
    if value_clip_range <= 0:
        value_clip_range = None

    agent = Agent(
        env_id=args.env_id,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        critic_lr=args.critic_lr,
        entropy_coef=args.entropy_coef,
        value_clip_range=value_clip_range,
        normalize_observations=not args.no_obs_normalization,
        lr_decay_steps=args.lr_decay_steps,
        min_lr_ratio=args.min_lr_ratio,
        rollout_steps=args.rollout_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        seed=seed,
    )

    try:
        if args.train:
            if args.checkpoint and not agent.load_model(args.checkpoint):
                raise SystemExit("checkpoint 加载失败，已停止训练。")
            agent.train(
                target_reward=target_reward,
                max_episodes=args.episodes,
                plot_interval=args.plot_interval,
            )
        elif not agent.load_model(args.checkpoint):
            raise SystemExit("未能加载模型，已停止评估。")

        agent.evaluate(
            num_episodes=args.eval_episodes,
            render=args.render,
        )
    finally:
        agent.close()


if __name__ == "__main__":
    main()
