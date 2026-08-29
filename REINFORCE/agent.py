import gymnasium as gym
from policy import PolicyNet
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple
import os
import matplotlib.pyplot as plt
import numpy as np
import datetime

DATE_FORMAT = "%m-%d %H:%M:%S"

# device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cpu' # 模型很小，用cpu就行

class Agent:
    def __init__(
        self,
        env_id: str = "CartPole-v1",
        device: str = "cpu",
        hidden_dim: int = 64,
        gamma: float = 0.99,
        lr: float = 1e-3,
    ):
        self.device = torch.device(device)
        self.hiddendim = hidden_dim
        self.gamma = gamma
        self.env_id = env_id

        # 主训练环境
        self.env = gym.make(env_id)
        self.obs_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n

        self.policy = PolicyNet(self.obs_dim, self.action_dim, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # 记录目录与日志
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.checkpoint_dir = os.path.join(base_dir, "checkpoints")
        self.plot_dir = os.path.join(base_dir, "plots")
        self.log_file = os.path.join(base_dir, "REINFORCE.log")

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

    def train(
        self,
        target_reward: float = 475.0,
        max_episodes: int = 1000,
        plot_interval: int = 20,
    ):
        print(f"开始训练 REINFORCE（目标平均奖励: {target_reward}）...")

        # 日志写入开始标记
        self._init_log()

        episode_rewards = []
        avg_rewards = []
        best_100_avg = -float("inf")

        for episode in range(1, max_episodes + 1):
            log_probs = []
            rewards = []

            obs, _ = self.env.reset()
            done = False
            episode_reward = 0.0

            # 轨迹采样
            while not done:
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float32, device=self.device
                )
                action, log_prob = self.policy.sample_action(obs_tensor)
                obs, reward, terminated, truncated, _ = self.env.step(action)

                log_probs.append(log_prob)
                rewards.append(reward)
                episode_reward += reward
                done = terminated or truncated

            # 计算折扣回报 (Discounted Returns)
            returns = []
            G = 0.0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.append(G)
            returns.reverse()
            returns = torch.tensor(
                returns, dtype=torch.float32, device=self.device
            )

            # 标准化 Returns（极大地稳定梯度）
            if len(returns) > 1:
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)

            # 计算损失并更新网络
            log_probs = torch.stack(log_probs)
            loss = -(log_probs * returns).sum()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 统计指标
            episode_rewards.append(episode_reward)
            last_100 = episode_rewards[-100:]
            current_avg = float(np.mean(last_100))
            avg_rewards.append(current_avg)

            # 保存最佳模型（覆盖保存，避免文件泛滥）
            if current_avg > best_100_avg and len(last_100) >= 10:
                best_100_avg = current_avg
                self._save_model(episode, current_avg, is_best=True)
                self._log_training(episode, episode_reward, current_avg, loss.item())
                print(
                    f"{datetime.datetime.now().strftime(DATE_FORMAT)}: "
                    f"Episode {episode:4d} | 单轮奖励: {episode_reward:5.1f} | "
                    f"近100轮均值: {current_avg:5.1f} | Loss: {loss.item():.4f}"
                )
                self._plot_reward(episode_rewards, avg_rewards)

            # 早停
            if current_avg >= target_reward and len(last_100) >= 100:
                print(
                    f"\n达到目标平均奖励 {target_reward}！在 Episode {episode} 提前结束！"
                )
                break

        # 训练结束后保存最终图谱和最终权重
        self._plot_reward(episode_rewards, avg_rewards)
        self._save_model(episode, current_avg, is_best=False)
        print("\n🎉 训练全部结束！")

    def evaluate(self, num_episodes: int = 5, render: bool = False):
        """测试已训练好的策略（使用贪心动作）"""
        eval_env = gym.make(
            self.env_id, render_mode="human" if render else None
        )
        print(f"\n开始策略评估 ({num_episodes} 轮)...")

        for ep in range(num_episodes):
            obs, _ = eval_env.reset()
            total_reward = 0.0
            done = False

            while not done:
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float32, device=self.device
                )
                action = self.policy.get_action(obs_tensor)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                total_reward += reward
                done = terminated or truncated

            print(f"评估轮次 {ep + 1:2d} | 总得分: {total_reward:5.1f}")
        eval_env.close()

    def load_model(self, model_path: str = "checkpoints/best_policy.pth"):
        """加载已训练好的模型权重"""
        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            return False

        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.policy.load_state_dict(checkpoint["model_state_dict"])
            print(f"成功加载模型: {os.path.basename(model_path)}")
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False

    def _save_model(self, episode: int, avg_reward: float, is_best: bool = True):
        """保存模型权重并打印绝对路径"""
        filename = (
            "best_policy.pth" if is_best else f"final_policy_ep{episode}.pth"
        )
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        torch.save(
            {
                "episode": episode,
                "model_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "avg_reward": avg_reward,
            },
            checkpoint_path,
        )

    def _plot_reward(self, episode_rewards, avg_rewards):
        """绘制波形图"""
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
        plt.title(f"REINFORCE Training - {self.env_id}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="upper left")

        plot_path = os.path.join(self.plot_dir, "training_curve.png")
        plt.savefig(plot_path, dpi=120, bbox_inches="tight")
        plt.close()

    def _init_log(self):
        with open(self.log_file, "w", encoding="utf-8") as f:
            f.write(
                f"\n{'='*20} 训练启动: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {'='*20}\n"
            )

    def _log_training(self, episode, episode_reward, avg_reward, loss):
        log_msg = f"{datetime.datetime.now().strftime(DATE_FORMAT)}: Episode {episode:4d} | Reward: {episode_reward:5.1f} | 100-Avg: {avg_reward:5.1f} | Loss: {loss:.4f}\n"
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_msg)

    def close(self):
        self.env.close()


if __name__ == "__main__":
    agent = Agent(env_id="LunarLander-v3", device=device, hidden_dim=128, lr=5E-4)

    # agent.train(target_reward=450, max_episodes=20000)
    agent.load_model()

    agent.evaluate(num_episodes=5, render=True)

    agent.close()
