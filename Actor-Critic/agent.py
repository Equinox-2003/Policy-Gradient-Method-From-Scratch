import argparse
import datetime
import os
import random
from typing import Dict, List, Optional, Sequence

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from policy import ActorCriticNet


DATE_FORMAT = "%m-%d %H:%M:%S"

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"  # 模型很小，用cpu就行


class RunningMeanStd:
    """Online observation normalization for continuous state features."""

    def __init__(self, obs_dim: int):
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.var = np.ones(obs_dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, observation: Sequence[float]):
        batch = np.asarray(observation, dtype=np.float64).reshape(1, -1)
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count

        mean_a = self.var * self.count
        mean_b = batch_var * batch_count
        correction = np.square(delta) * self.count * batch_count / total_count
        new_var = (mean_a + mean_b + correction) / total_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-6)
        self.count = total_count

    def normalize(self, observation: Sequence[float]) -> np.ndarray:
        return (
            np.asarray(observation, dtype=np.float32) - self.mean
        ) / np.sqrt(self.var + 1e-8)

    def state_dict(self) -> Dict[str, object]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: Dict[str, object]):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


class Agent:
    def __init__(
        self,
        env_id: str = "CartPole-v1",
        device: str = "cpu",
        hidden_dim: int = 128,
        gamma: float = 0.99,
        lr: float = 3e-4,
        critic_lr: float = 1e-3,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        seed: Optional[int] = 42,
    ):
        self.device = torch.device(device)
        self.hiddendim = hidden_dim
        self.gamma = gamma
        self.env_id = env_id
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.seed = seed

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        # 主训练环境
        self.env = gym.make(env_id)
        self.obs_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n
        self.obs_rms = RunningMeanStd(self.obs_dim)

        if seed is not None:
            self.env.action_space.seed(seed)

        self.policy = ActorCriticNet(
            self.obs_dim, self.action_dim, hidden_dim=hidden_dim
        ).to(self.device)
        self.actor_optimizer = optim.Adam(self.policy.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(
            self.policy.critic.parameters(), lr=critic_lr
        )

        # 记录目录与日志
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = base_dir
        self.env_name = env_id.replace("/", "_")
        self.checkpoint_dir = os.path.join(
            base_dir, "checkpoints", self.env_name
        )
        self.plot_dir = os.path.join(base_dir, "plots", self.env_name)
        self.log_file = os.path.join(
            base_dir, f"ACTOR_CRITIC_{self.env_name}.log"
        )

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

    def train(
        self,
        target_reward: float = 475.0,
        max_episodes: int = 2000,
        plot_interval: int = 20,
    ) -> Dict[str, object]:
        """Train the agent with episodic Actor-Critic updates."""
        print(f"开始训练 Actor-Critic（目标平均奖励: {target_reward}）...")

        self._init_log()

        episode_rewards: List[float] = []
        avg_rewards: List[float] = []
        best_100_avg = -float("inf")
        current_avg = -float("inf")
        last_episode = 0

        for episode in range(1, max_episodes + 1):
            last_episode = episode
            log_probs: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            next_values: List[torch.Tensor] = []
            entropies: List[torch.Tensor] = []
            bootstrap_masks: List[float] = []
            rewards: List[float] = []

            reset_seed = None if self.seed is None else self.seed + episode - 1
            obs, _ = self.env.reset(seed=reset_seed)
            done = False
            terminated = False
            episode_reward = 0.0

            # 轨迹采样
            while not done:
                obs_tensor = self._obs_tensor(obs, update=True)
                action, log_prob, entropy, value = self.policy.sample_action(
                    obs_tensor
                )
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                # 终止状态不能 bootstrap；时间截断仍可用 V(s_T) 引导。
                if terminated:
                    next_value = torch.zeros(
                        (), dtype=torch.float32, device=self.device
                    )
                    bootstrap_masks.append(0.0)
                else:
                    next_obs_tensor = self._obs_tensor(
                        next_obs, update=truncated
                    )
                    next_value = self.policy.get_value(next_obs_tensor)
                    bootstrap_masks.append(1.0)

                log_probs.append(log_prob)
                values.append(value)
                next_values.append(next_value)
                entropies.append(entropy)
                rewards.append(float(reward))
                episode_reward += float(reward)
                obs = next_obs
                done = terminated or truncated

            values_tensor = torch.stack(values)
            next_values_tensor = torch.stack(next_values)
            log_probs_tensor = torch.stack(log_probs)
            entropies_tensor = torch.stack(entropies)

            # 用 GAE 估计 advantage，兼顾单步 TD 的低方差与完整回报的低偏差。
            returns, advantages = self._compute_gae(
                rewards,
                values_tensor,
                next_values_tensor,
                bootstrap_masks,
            )
            normalized_advantages = self._normalize(advantages)

            actor_loss = (
                -(log_probs_tensor * normalized_advantages).mean()
                - self.entropy_coef * entropies_tensor.mean()
            )
            critic_loss = self.value_coef * F.smooth_l1_loss(
                values_tensor, returns
            )

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy.actor.parameters(), self.max_grad_norm
            )
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.max_grad_norm
            )
            self.critic_optimizer.step()

            # 统计指标
            episode_rewards.append(episode_reward)
            last_100 = episode_rewards[-100:]
            current_avg = float(np.mean(last_100))
            avg_rewards.append(current_avg)

            if current_avg > best_100_avg and len(last_100) >= 10:
                best_100_avg = current_avg
                self._save_model(episode, current_avg, is_best=True)

            if episode == 1 or episode % plot_interval == 0:
                self._log_training(
                    episode,
                    episode_reward,
                    current_avg,
                    actor_loss.item(),
                    critic_loss.item(),
                )
                print(
                    f"{datetime.datetime.now().strftime(DATE_FORMAT)}: "
                    f"Episode {episode:4d} | 单轮奖励: {episode_reward:6.1f} | "
                    f"近100轮均值: {current_avg:6.1f} | "
                    f"Actor Loss: {actor_loss.item():8.4f} | "
                    f"Critic Loss: {critic_loss.item():8.4f}"
                )
                self._plot_reward(episode_rewards, avg_rewards)

            # 早停
            if current_avg >= target_reward and len(last_100) >= 100:
                print(
                    f"\n达到目标平均奖励 {target_reward}！在 Episode {episode} 提前结束！"
                )
                break

        self._plot_reward(episode_rewards, avg_rewards)
        self._save_model(last_episode, current_avg, is_best=False)
        print("\n训练全部结束！")

        return {
            "episodes": last_episode,
            "episode_rewards": episode_rewards,
            "avg_rewards": avg_rewards,
            "best_100_avg": best_100_avg,
        }

    def evaluate(self, num_episodes: int = 5, render: bool = False) -> List[float]:
        """测试已训练好的策略（使用贪心动作）。"""
        eval_env = gym.make(
            self.env_id, render_mode="human" if render else None
        )
        eval_rewards: List[float] = []
        print(f"\n开始策略评估 ({num_episodes} 轮)...")

        try:
            for ep in range(num_episodes):
                eval_seed = None if self.seed is None else self.seed + ep
                obs, _ = eval_env.reset(seed=eval_seed)
                total_reward = 0.0
                done = False

                while not done:
                    obs_tensor = self._obs_tensor(obs, update=False)
                    action = self.policy.get_action(obs_tensor)
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    total_reward += float(reward)
                    done = terminated or truncated

                eval_rewards.append(total_reward)
                print(
                    f"评估轮次 {ep + 1:2d} | 总得分: {total_reward:6.1f}"
                )
        finally:
            eval_env.close()

        return eval_rewards

    def load_model(self, model_path: Optional[str] = None) -> bool:
        """加载已训练好的模型权重。"""
        if model_path is None:
            model_path = os.path.join(self.checkpoint_dir, "best_policy.pth")
        elif not os.path.isabs(model_path):
            model_path = os.path.join(self.base_dir, model_path)

        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            return False

        try:
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=False
            )
            self.policy.load_state_dict(checkpoint["model_state_dict"])
            if "actor_optimizer_state_dict" in checkpoint:
                self.actor_optimizer.load_state_dict(
                    checkpoint["actor_optimizer_state_dict"]
                )
            if "critic_optimizer_state_dict" in checkpoint:
                self.critic_optimizer.load_state_dict(
                    checkpoint["critic_optimizer_state_dict"]
                )
            if "obs_rms" in checkpoint:
                self.obs_rms.load_state_dict(checkpoint["obs_rms"])
            print(f"成功加载模型: {os.path.basename(model_path)}")
            return True
        except (KeyError, RuntimeError, OSError) as error:
            print(f"加载模型失败: {error}")
            return False

    def _compute_gae(
        self,
        rewards: Sequence[float],
        values: torch.Tensor,
        next_values: torch.Tensor,
        bootstrap_masks: Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute detached value targets and GAE advantages for one trajectory."""
        reward_tensor = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        )
        mask_tensor = torch.as_tensor(
            bootstrap_masks, dtype=torch.float32, device=self.device
        )
        deltas = (
            reward_tensor
            + self.gamma * next_values * mask_tensor
            - values.detach()
        )

        advantages: List[torch.Tensor] = []
        gae = torch.zeros((), dtype=torch.float32, device=self.device)
        for delta, mask in zip(
            reversed(deltas), reversed(mask_tensor)
        ):
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages.append(gae)

        advantages.reverse()
        advantages_tensor = torch.stack(advantages).detach()
        returns = (advantages_tensor + values.detach()).detach()
        return returns, advantages_tensor

    def _obs_tensor(self, obs: Sequence[float], update: bool) -> torch.Tensor:
        if update:
            self.obs_rms.update(obs)
        normalized_obs = self.obs_rms.normalize(obs)
        return torch.as_tensor(
            normalized_obs, dtype=torch.float32, device=self.device
        )

    @staticmethod
    def _normalize(values: torch.Tensor) -> torch.Tensor:
        if values.numel() <= 1:
            return values
        return (values - values.mean()) / (values.std(unbiased=False) + 1e-8)

    def _save_model(self, episode: int, avg_reward: float, is_best: bool = True):
        """保存模型权重并打印绝对路径。"""
        filename = (
            "best_policy.pth" if is_best else f"final_policy_ep{episode}.pth"
        )
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        torch.save(
            {
                "episode": episode,
                "model_state_dict": self.policy.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "obs_rms": self.obs_rms.state_dict(),
                "avg_reward": avg_reward,
                "env_id": self.env_id,
            },
            checkpoint_path,
        )

    def _plot_reward(
        self, episode_rewards: Sequence[float], avg_rewards: Sequence[float]
    ):
        """绘制训练奖励曲线。"""
        plt.figure(figsize=(10, 5))
        plt.plot(
            episode_rewards,
            alpha=0.3,
            color="steelblue",
            label="Episode Reward",
        )
        plt.plot(
            avg_rewards,
            color="firebrick",
            linewidth=2.0,
            label="100-Episode Moving Avg",
        )
        plt.title(f"Actor-Critic Training - {self.env_id}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="upper left")

        plot_path = os.path.join(self.plot_dir, "training_curve.png")
        plt.savefig(plot_path, dpi=120, bbox_inches="tight")
        plt.close()

    def _init_log(self):
        with open(self.log_file, "w", encoding="utf-8") as file:
            file.write(
                f"\n{'=' * 20} 训练启动: "
                f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                f"{'=' * 20}\n"
            )

    def _log_training(
        self,
        episode: int,
        episode_reward: float,
        avg_reward: float,
        actor_loss: float,
        critic_loss: float,
    ):
        log_msg = (
            f"{datetime.datetime.now().strftime(DATE_FORMAT)}: "
            f"Episode {episode:4d} | Reward: {episode_reward:6.1f} | "
            f"100-Avg: {avg_reward:6.1f} | "
            f"Actor Loss: {actor_loss:8.4f} | "
            f"Critic Loss: {critic_loss:8.4f}\n"
        )
        with open(self.log_file, "a", encoding="utf-8") as file:
            file.write(log_msg)

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate Actor-Critic.")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--train", action="store_true", help="开始训练")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--target-reward", type=float, default=475.0)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    agent = Agent(
        env_id=args.env_id,
        device=device,
        hidden_dim=128,
        lr=3e-4 if "LunarLander" in args.env_id else 1e-3,
        critic_lr=1e-3,
        seed=args.seed,
    )

    try:
        if args.train:
            agent.train(
                target_reward=args.target_reward,
                max_episodes=args.episodes,
            )
        else:
            agent.load_model(args.checkpoint)

        agent.evaluate(num_episodes=args.eval_episodes, render=args.render)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
